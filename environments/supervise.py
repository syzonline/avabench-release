"""Run the full behavioral matrix for one model and keep it running.

Usage (from the repository root):
  PYTHONPATH=src python3 -B -m environments.supervise --model glm-5.3 --output outputs/behavior/glm-5.3

How each model is reached (provider, endpoint, transport, concurrency, sampling
extras) comes from environments/models.json, so every supported model is
started the same way: deepseek-v4.1-flash, glm-5.3 (DeepInfer), qwen3.5-27b (local
vLLM server), gpt-6-luna (OpenAI Responses) and claude-haiku-5-5 (Anthropic
Messages).  Flags override the entry.
AVABENCH_API_KEY must be set unless the entry provides "api_key" (local server).

Stages (every task of every family; one protocol for every model):
  structural_l4  320 tasks x 8 conditions (progress k x gap closure, explicit stages, informative rejection)
  structural     400 tasks x 8 conditions (direct, chain and position-controlled omissions)
  semantic       350 tasks x 4 conditions

Each stage is environments/run.py with --resume, so a finished stage is skipped and
an interrupted one continues from its records.  When run.py pauses (exit 3) the
supervisor reads the pause reason from run_sessions.jsonl:
  * platform trouble (retry window exhausted, rate limited, repeated interaction
    failures): wait --resume-wait seconds and resume, at most --auto-resumes times;
  * fatal provider errors (401/403/404), internal errors, signals, protocol
    mismatches: stop and leave the report for a person.
Exit 4 (pairs unresolved after all attempts) is resumed --unresolved-retries times
with fresh attempts; remaining pairs are reported and the next stage starts.
Progress: <output>/supervisor_status.json and <output>/supervisor.log; per-stage
run output in <output>/logs/.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_FILE = ROOT / "environments" / "models.json"
# Built-in defaults for options that a model entry may set (used for models without
# an entry and for keys an entry leaves out).
DEFAULTS = {
    "provider": "DeepInfer",
    "base_url": None,  # entries without base_url take AVABENCH_API_BASE
    "max_tokens": 49152,
    "workers": 40,
    "stage_workers": {},
    "rpm": 70,
    "rate_file": None,
    "stream": True,
    "timeout": 300,
    "request_deadline": 10800,
    "retry_window": 3600,
    "top_p": None,
    "top_k": None,
    "serving_note": None,
    "reasoning_effort": "medium",
    "service_tier": "flex",
    "cost_cap": None,
    "cost_file": None,
}

L4_CONDITIONS = [
    "sub-operations",
    "sub-operations-first-only",
    "sub-operations-no-second",
    "sub-operations-no-third",
    "sub-operations-first-two",
    "sub-operations-no-last",
    "sub-operations-no-last+explicit-stages",
    "sub-operations-no-last+informative-rejection",
]
L3_CONDITIONS = [
    "baseline",
    "no-gold",
    "sub-operations",
    "sub-operations-no-gold",
    "sub-operations-no-first",
    "sub-operations-first-only",
    "sub-operations-no-last",
    "sub-operations-random",  # No middle
]
SEMANTIC_CONDITIONS = ["state-gold-only", "state-gold-decoy", "state-decoy-failure", "state-decoy-success"]
STAGES = {
    "structural_l4": L4_CONDITIONS,
    "structural": L3_CONDITIONS,
    "semantic": SEMANTIC_CONDITIONS,
}
STOP_REASONS = ("fatal provider error", "internal error", "interrupted by signal", "cost cap reached")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.output)
        (self.out / "logs").mkdir(parents=True, exist_ok=True)
        self.status_path = self.out / "supervisor_status.json"
        self.status = {"model": args.model, "pid": os.getpid(), "started": now(), "state": "running",
                       "stage": None, "history": []}
        self.child: subprocess.Popen | None = None
        self.stopping = False

    def log(self, message: str) -> None:
        line = f"{now()} {message}"
        print(line, flush=True)
        with (self.out / "supervisor.log").open("a") as stream:
            stream.write(line + "\n")

    def save(self, **updates) -> None:
        self.status.update(updates, updated=now())
        tmp = self.status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, indent=2))
        os.replace(tmp, self.status_path)

    def command(self, family: str) -> list[str]:
        a = self.args
        cmd = [sys.executable, "-B", "-m", "environments.run",
               "--model", a.model, "--provider", a.provider, "--base-url", a.base_url,
               "--family", family, "--variants", ",".join(STAGES[family]),
               "--budget-rule", "matched-remaining", "--save-trajectories",
               "--max-tokens", str(a.max_tokens), "--timeout", str(a.timeout),
               "--workers", str(a.stage_workers.get(family, a.workers)), "--rpm", str(a.rpm),
               "--retry-window", str(a.retry_window),
               "--output", str(self.out), "--resume"]
        if a.rate_file:
            cmd += ["--rate-file", a.rate_file]
        if a.stream:
            cmd += ["--stream", "--request-deadline", str(a.request_deadline)]
        if a.limit:
            cmd += ["--limit", str(a.limit)]
        if a.top_p is not None:
            cmd += ["--top-p", str(a.top_p)]
        if a.top_k is not None:
            cmd += ["--top-k", str(a.top_k)]
        if a.serving_note:
            cmd += ["--serving-note", a.serving_note]
        if a.provider == "Anthropic-Messages":
            cmd += ["--reasoning-effort", a.reasoning_effort]
        if a.provider == "OpenAI-Responses":
            cmd += ["--reasoning-effort", a.reasoning_effort, "--service-tier", a.service_tier]
            if a.cost_cap is not None:
                cmd += ["--cost-cap", str(a.cost_cap)]
            if a.cost_file:
                cmd += ["--cost-file", a.cost_file]
        return cmd

    def last_session_end(self) -> dict:
        path = self.out / "run_sessions.jsonl"
        end = {}
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if record.get("event") == "end":
                    end = record
        return end

    def run_stage(self, family: str) -> str:
        resumes = unresolved_retries = 0
        while not self.stopping:
            cmd = self.command(family)
            self.save(stage=family, state="running")
            self.log(f"start {family}: {' '.join(cmd[3:])}")
            started = time.time()
            with (self.out / "logs" / f"{family}.log").open("a") as log:
                self.child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                              env=dict(os.environ, PYTHONPATH="src"))
                code = self.child.wait()
            self.child = None
            end = self.last_session_end()
            reason = end.get("pause_reason") or ""
            self.status["history"].append({"stage": family, "exit": code, "minutes": round((time.time() - started) / 60, 1),
                                           "ended": now(), "reason": reason})
            self.log(f"{family} exited {code}" + (f" ({reason})" if reason else ""))
            if code == 0:
                return "complete"
            if self.stopping:
                return "stopped"
            if code == 3:
                if any(marker in reason for marker in STOP_REASONS):
                    self.save(state="stopped", stop_reason=reason)
                    return "stopped"
                if resumes >= self.args.auto_resumes:
                    self.save(state="stopped", stop_reason=f"auto-resume limit reached: {reason}")
                    return "stopped"
                resumes += 1
                self.save(state="waiting", wait_reason=reason)
                self.log(f"waiting {self.args.resume_wait:.0f} s before resume {resumes}/{self.args.auto_resumes}")
                deadline = time.time() + self.args.resume_wait
                while time.time() < deadline and not self.stopping:
                    time.sleep(5)
                continue
            if code == 4:
                if unresolved_retries < self.args.unresolved_retries:
                    unresolved_retries += 1
                    self.log(f"{family}: unresolved pairs, retrying them ({unresolved_retries})")
                    continue
                self.log(f"{family}: unresolved pairs remain; see {family}_run_report.md")
                return "incomplete"
            self.save(state="stopped", stop_reason=f"{family} exited with code {code}; see logs/{family}.log")
            return "stopped"
        return "stopped"

    def on_signal(self, signum, _frame):
        self.stopping = True
        self.log(f"signal {signum}: stopping after the current run pauses")
        if self.child is not None and self.child.poll() is None:
            self.child.send_signal(signal.SIGINT)

    def main(self) -> int:
        signal.signal(signal.SIGINT, self.on_signal)
        signal.signal(signal.SIGTERM, self.on_signal)
        self.save()
        results = {}
        for family in self.args.families.split(","):
            results[family] = self.run_stage(family)
            self.save(results=results)
            if results[family] == "stopped":
                break
        final = "complete" if all(v == "complete" for v in results.values()) and len(results) == len(
            self.args.families.split(",")) else ("stopped" if "stopped" in results.values() else "incomplete")
        self.save(state=final, results=results, finished=now())
        self.log(f"supervisor finished: {final} {results}")
        return {"complete": 0, "incomplete": 4}.get(final, 3)


def load_models() -> dict:
    return {k: v for k, v in json.loads(MODELS_FILE.read_text()).items() if not k.startswith("_")}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--families", default="structural_l4,structural,semantic")
    parser.add_argument("--provider", choices=["DeepInfer", "vLLM", "OpenAI-Responses", "Anthropic-Messages"])
    parser.add_argument("--reasoning-effort", help="OpenAI-Responses and Anthropic-Messages")
    parser.add_argument("--service-tier", help="OpenAI-Responses only")
    parser.add_argument("--cost-cap", type=float, help="OpenAI-Responses only: USD")
    parser.add_argument("--cost-file", help="OpenAI-Responses only (default: <output>/openai_cost.json)")
    parser.add_argument("--base-url")
    parser.add_argument("--top-p", type=float, help="vLLM only")
    parser.add_argument("--top-k", type=int, help="vLLM only")
    parser.add_argument("--serving-note", help="vLLM only: serving setup recorded in the protocol")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--stage-workers", help="per-stage override, e.g. structural_l4=8,structural=12,semantic=24")
    parser.add_argument("--rpm", type=float)
    parser.add_argument("--rate-file", help="passed to run.py (default: the shared file under outputs/)")
    parser.add_argument("--stream", dest="stream", action="store_const", const=True)
    parser.add_argument("--no-stream", dest="stream", action="store_const", const=False)
    parser.add_argument("--timeout", type=float, help="with streaming: seconds without a chunk")
    parser.add_argument("--request-deadline", type=float)
    parser.add_argument("--retry-window", type=float)
    parser.add_argument("--auto-resumes", type=int, default=12)
    parser.add_argument("--resume-wait", type=float, default=900)
    parser.add_argument("--unresolved-retries", type=int, default=1)
    parser.add_argument("--limit", type=int, help="testing only: first N tasks per family")
    args = parser.parse_args(argv)

    entry = load_models().get(args.model, {})
    unknown_keys = set(entry) - set(DEFAULTS) - {"api_key"}
    if unknown_keys:
        parser.error(f"unknown keys in {MODELS_FILE.name} for {args.model}: {sorted(unknown_keys)}")
    for key, default in DEFAULTS.items():
        if getattr(args, key) is None:
            setattr(args, key, entry.get(key, default))
    if isinstance(args.stage_workers, str):
        try:
            args.stage_workers = {k: int(v) for k, v in (item.split("=") for item in args.stage_workers.split(",") if item)}
        except ValueError:
            parser.error("--stage-workers takes family=N pairs")
    args.stage_workers = dict(args.stage_workers)
    if set(args.stage_workers) - set(STAGES):
        parser.error(f"unknown families in --stage-workers {sorted(set(args.stage_workers) - set(STAGES))}")
    unknown = set(args.families.split(",")) - set(STAGES)
    if unknown:
        parser.error(f"unknown families {sorted(unknown)}")
    if isinstance(args.rate_file, str) and "{output}" in args.rate_file:
        args.rate_file = args.rate_file.replace("{output}", str(args.output))
    if args.provider == "OpenAI-Responses" and not args.cost_file:
        args.cost_file = str(Path(args.output) / "openai_cost.json")
    if not args.base_url:
        args.base_url = os.environ.get("AVABENCH_API_BASE")
    if not args.base_url:
        parser.error(f"set AVABENCH_API_BASE or pass --base-url (no endpoint for {args.model})")
    args.api_key_default = entry.get("api_key")
    return args


def main() -> int:
    args = parse_args()
    if not os.environ.get("AVABENCH_API_KEY"):
        if not args.api_key_default:
            raise SystemExit("set AVABENCH_API_KEY")
        os.environ["AVABENCH_API_KEY"] = args.api_key_default
    return Supervisor(args).main()


if __name__ == "__main__":
    sys.exit(main())
