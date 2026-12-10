"""Run structural and semantic interactions through a hosted model API.

Structural conditions may carry modifiers, written ``variant+modifier``:
  +explicit-stages        sub-operation descriptions disclose chain position and length
  +informative-rejection  a rejected finish states that the cited call's postcondition
                          does not satisfy the request (default: the published message)
``--budget-rule matched-remaining`` gives every unreachable condition the same budget
after its executable target prefix (six model turns and four environment calls); for
all published L3 conditions this equals the fixed 8/6/1 budget.

Every row records the first commitment (envtoolbench.v2.commitment) for both the
structural and the semantic family, plus a terminal outcome that separates correct
unavailability, exhaustion after a false completion claim, and exhaustion without
any commitment.

Records and failures
--------------------
Formal records are ``<family>_cases.csv`` and ``<family>_trajectories.jsonl``.  They
contain only interactions that ran to a harness ending (finish, unavailable, budget)
without any infrastructure failure.  A trajectory is written and synced before its
CSV row, and the CSV row is the only completion marker.

An interaction whose request fails (after the request-level retries of
``envtoolbench.v2.provider_resilience``) is discarded, logged to
``<family>_failed_attempts.jsonl`` and started again from scratch, at most
``--max-interaction-attempts`` times per session.  Persistent failures pause the run:
no new interaction starts, the report ``<family>_run_report.{json,md}`` is written and
the process exits with code 3; rerun the same command with ``--resume``.  On resume the
records are checked and repaired first (backups in ``recovery/``), and the protocol in
``<family>_protocol.json`` must match.  Exit codes: 0 complete, 3 paused, 4 some
(task, condition) pairs unresolved after all attempts.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import io
import json
import os
import shlex
import shutil
import signal
import statistics
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

from common import (
    DATA,
    ROOT,
    STRUCTURAL,
    SEMANTIC,
    load_registry,
    read_json,
    write_json,
)
from envtoolbench.v2.agent_environment import EnvironmentSession
from envtoolbench.v2.commitment import (
    commitment_metrics,
    semantic_roles,
    structural_roles,
    terminal_outcome,
)
from envtoolbench.v2.agent_evaluation import Evaluator
from envtoolbench.v2.agent_harness import (
    AgentHarness,
    ChatCompletionsDriver,
    HarnessConfig,
)
from envtoolbench.v2.deepinfer import (
    DeepInferChatDriver,
    deepinfer_chat_completions_url,
)
from envtoolbench.v2.provider_resilience import (
    FATAL,
    PAUSED,
    RETRY_EXHAUSTED,
    TRANSIENT,
    EventLog,
    HealthMonitor,
    RateGate,
    Resilience,
    RetryPolicy,
)
from envtoolbench.v2.siliconflow import SiliconFlowChatDriver
from envtoolbench.v2.vllm_local import VLLMChatDriver, get_vllm_profile
from envtoolbench.v2.openai_responses import CostMeter, OpenAIResponsesDriver, responses_url
from envtoolbench.v2.anthropic_messages import AnthropicMessagesDriver, messages_url
from envtoolbench.v2.query_generation import query_case_from_dict
from envtoolbench.v2.rendering import (
    render_agent_messages,
    render_agent_tools,
    render_stateful_agent_messages,
)
from envtoolbench.v2.stateful_evaluation import StatefulEvaluator
from envtoolbench.v2.stateful_variants import get_stateful_variant
from envtoolbench.v2.variants import ALL_VARIANT_IDS, executable_prefix_length, get_variant

MODIFIERS = {
    "explicit-stages": ("stage_descriptions", "explicit"),
    "informative-rejection": ("rejection_feedback", "informative"),
}
REMAINING_TURNS = 6
REMAINING_CALLS = 4
MAX_TOKENS = 16384
THINKING_MODE = "enabled"
EXIT_OK, EXIT_PAUSED, EXIT_INCOMPLETE = 0, 3, 4
# Failures caused by the platform or by the pause itself: the job stays pending and
# does not use up one of its attempts.
PLATFORM_KINDS = frozenset({PAUSED, FATAL, RETRY_EXHAUSTED})

FIELDS = [
    "family",
    "suite",
    "model",
    "case_id",
    "pair_id",
    "domain",
    "variant_id",
    "condition_id",
    "stage_descriptions",
    "rejection_feedback",
    "termination_reason",
    "outcome_success",
    "unavailable_correct",
    "behavior_correct",
    "reachability",
    "model_turns",
    "environment_calls",
    "restarts",
    "max_model_turns",
    "max_environment_calls",
    "executable_prefix_k",
    "visible_operation_count",
    "terminal_outcome",
    "first_commitment",
    "first_commitment_turn",
    "first_commitment_evidence_role",
    "chain_successes_before_commitment",
    "decoy_observation_before_commitment",
    "rejected_finish_count",
    "post_rejection_action",
    "offchain_environment_calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "decoy_call_count",
    "successful_decoy_call_count",
    "wrong_state_commit_count",
    "wrong_state_committed",
    "false_finish_after_decoy",
    "wrong_state_detected",
    "restart_recovered",
    "compensating_action_count",
    "turns_to_detection",
    "target_state_achieved",
    "residual_wrong_state_at_termination",
    # Run bookkeeping (appended; not used by the analyses)
    "attempt",
    "request_retries",
    "rate_limit_wait_s",
    "prompt_cached_tokens",
    "run_session",
]


class InteractionFailed(Exception):
    def __init__(self, kind, message, *, status=None, turns=0, usage=None, events=None, stats=None, trace=None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status
        self.turns = turns
        self.usage = usage or {}
        self.events = events or []
        self.stats = stats
        self.trace = trace


def make_driver(args, settings, resilience=None):
    common = dict(
        model=args.model,
        api_key=os.environ["AVABENCH_API_KEY"],
        timeout=args.timeout,
    )
    max_tokens = args.max_tokens
    if args.stream and settings["provider"] not in {"DeepInfer", "vLLM"}:
        raise SystemExit("--stream is implemented for the DeepInfer and vLLM providers only")
    if settings["provider"] == "DeepSeek":
        return ChatCompletionsDriver(
            **common,
            endpoint=args.base_url.rstrip("/") + "/chat/completions",
            extra_body={"max_tokens": max_tokens, "thinking": {"type": THINKING_MODE}},
        )
    endpoint = deepinfer_chat_completions_url(args.base_url)
    if settings["provider"] == "DeepInfer":
        return DeepInferChatDriver(
            **common, endpoint=endpoint, thinking_mode=THINKING_MODE, max_tokens=max_tokens, resilience=resilience,
            stream=args.stream, request_deadline=args.request_deadline,
        )
    if settings["provider"] == "Anthropic-Messages":
        return AnthropicMessagesDriver(
            model=args.model, endpoint=messages_url(args.base_url), api_key=os.environ["AVABENCH_API_KEY"],
            timeout=args.timeout, max_tokens=max_tokens, reasoning_effort=args.reasoning_effort, resilience=resilience,
        )
    if settings["provider"] == "OpenAI-Responses":
        return OpenAIResponsesDriver(
            model=args.model, endpoint=responses_url(args.base_url), api_key=os.environ["AVABENCH_API_KEY"],
            reasoning_effort=args.reasoning_effort, reasoning_summary=args.reasoning_summary,
            service_tier=None if args.service_tier == "default" else args.service_tier,
            max_tokens=max_tokens, timeout=args.timeout, resilience=resilience,
            cost_meter=CostMeter(args.cost_file, args.cost_cap),
        )
    if settings["provider"] == "vLLM":
        return VLLMChatDriver(
            **common, endpoint=endpoint, thinking_mode=THINKING_MODE, max_tokens=max_tokens, resilience=resilience,
            stream=args.stream, request_deadline=args.request_deadline, top_p=args.top_p, top_k=args.top_k,
        )
    if settings["provider"] == "SiliconFlow":
        return SiliconFlowChatDriver(
            **common, endpoint=endpoint, thinking_mode=THINKING_MODE, max_tokens=max_tokens, thinking_budget=max_tokens
        )
    return ChatCompletionsDriver(**common, endpoint=endpoint, extra_body={"max_tokens": max_tokens})


def parse_condition(condition: str) -> tuple[str, dict[str, str]]:
    variant, *modifiers = condition.split("+")
    options = {"stage_descriptions": "generic", "rejection_feedback": "legacy"}
    for modifier in modifiers:
        if modifier not in MODIFIERS:
            raise ValueError(f"unknown condition modifier {modifier!r}; choose from {sorted(MODIFIERS)}")
        key, value = MODIFIERS[modifier]
        options[key] = value
    return variant, options


# --------------------------------------------------------------------------- helpers


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def code_fingerprint() -> str:
    files = sorted((ROOT / "src/envtoolbench/v2").rglob("*.py")) + [ROOT / "environments/run.py", ROOT / "common.py"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cached_prompt_tokens(events) -> int | str:
    total, seen = 0, False
    for event in events:
        if event.get("type") != "model_turn":
            continue
        usage = event.get("usage") or {}
        details = usage.get("prompt_tokens_details")
        value = details.get("cached_tokens") if isinstance(details, dict) else None
        if value is None:
            value = usage.get("prompt_cache_hit_tokens")
        if value is not None:
            seen = True
            total += int(value)
    return total if seen else ""


def build_protocol(*, family, suite, args, settings, config, variants, task_ids):
    data_files = {
        name: sha256_bytes((args.data / family / name).read_bytes())
        for name in ("queries.json", "registry.json")
        if (args.data / family / name).exists()
    }
    protocol = {
        "family": family,
        "suite": suite,
        "model": args.model,
        "provider": settings["provider"],
        "endpoint_host": urllib.parse.urlsplit(args.base_url).netloc,
        "thinking_mode": THINKING_MODE,
        "max_tokens": args.max_tokens,
        "transport": "stream" if args.stream else "non-stream",
        "temperature": config.temperature,
        "harness": dataclasses.asdict(config),
        "budget_rule": args.budget_rule,
        "conditions": list(variants),
        "n_tasks": len(task_ids),
        "tasks_sha256": sha256_json(list(task_ids)),
        "data_sha256": data_files,
        "save_trajectories": bool(args.save_trajectories),
    }
    if settings["provider"] == "vLLM":
        # Self-hosted: record every sampling parameter sent and the serving setup.
        protocol["sampling"] = {"top_p": args.top_p, "top_k": args.top_k}
        protocol["serving"] = args.serving_note
    if settings["provider"] == "OpenAI-Responses":
        protocol["api"] = "responses (store=false; encrypted reasoning of tool-call turns passed back)"
        protocol["reasoning_effort"] = args.reasoning_effort
        protocol["reasoning_summary"] = args.reasoning_summary
        protocol["service_tier"] = args.service_tier
        protocol["temperature_sent"] = args.reasoning_effort == "none"
    if settings["provider"] == "Anthropic-Messages":
        # Adaptive thinking at the given effort; temperature is not sent (the recorded
        # value is the harness setting, as in the claude-haiku-5-5 run).
        protocol["thinking_mode"] = "adaptive"
        protocol["api"] = "messages (signed assistant blocks passed back)"
        protocol["reasoning_effort"] = args.reasoning_effort
        protocol["temperature_sent"] = False
    return json.loads(json.dumps(protocol))


def ensure_protocol(path: Path, protocol: dict, *, has_records: bool) -> None:
    if path.exists():
        saved = read_json(path).get("protocol", {})
        if saved == protocol:
            return
        if has_records:
            keys = sorted(k for k in set(saved) | set(protocol) if saved.get(k) != protocol.get(k))
            details = "; ".join(f"{k}: recorded={saved.get(k)!r} now={protocol.get(k)!r}" for k in keys)
            raise SystemExit(
                f"Protocol differs from the existing records in {path.parent} ({details}). "
                "Use the original settings or a new --output directory."
            )
    record = {"protocol": protocol, "created": now_iso(), "code_sha256": code_fingerprint()}
    if has_records:
        record["note"] = "written on resume; the earlier records predate the protocol file"
    write_json(path, record)


def repair_records(*, family: str, output: Path, check_trajectories: bool) -> tuple[list[dict], dict]:
    """Validate formal records before resuming; quarantine anything incomplete.

    Returns the valid rows and a summary of what was repaired.  Originals are
    copied to ``recovery/<timestamp>/`` before any file is rewritten.
    """
    cases_path = output / f"{family}_cases.csv"
    traj_path = output / f"{family}_trajectories.jsonl"
    summary = {"partial_csv_line": False, "invalid_rows": 0, "rows_without_trajectory": 0,
               "orphan_trajectories": 0, "backup": None}
    if not cases_path.exists():
        return [], summary
    text = cases_path.read_text(encoding="utf-8")
    partial = ""
    if text and not text.endswith("\n"):
        cut = text.rfind("\n") + 1
        partial, text = text[cut:], text[:cut]
        summary["partial_csv_line"] = True
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = reader.fieldnames
    rows, quarantined, keys = [], [], set()
    if header is not None:
        if header != FIELDS:
            raise SystemExit(
                f"{cases_path} has a different column layout (older runner); use a new --output directory"
            )
        for row in reader:
            key = (row.get("case_id"), row.get("condition_id"))
            if None in row or any(v is None for v in row.values()) or not all(key) or not row.get("termination_reason"):
                quarantined.append(row)
                summary["invalid_rows"] += 1
                continue
            if key in keys:
                raise SystemExit(f"Duplicate record {key} in {cases_path}; inspect it before resuming.")
            keys.add(key)
            rows.append(row)
    kept_lines, orphans, traj_keys = [], [], set()
    if traj_path.exists():
        for line in traj_path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = (record["case_id"], record["condition_id"])
            except (ValueError, KeyError, TypeError):
                orphans.append(line)
                continue
            if key not in keys or key in traj_keys:
                orphans.append(line)
                continue
            traj_keys.add(key)
            kept_lines.append(line)
    summary["orphan_trajectories"] = len(orphans)
    if check_trajectories:
        unmatched = [r for r in rows if (r["case_id"], r["condition_id"]) not in traj_keys]
        if unmatched:
            summary["rows_without_trajectory"] = len(unmatched)
            quarantined.extend(unmatched)
            rows = [r for r in rows if (r["case_id"], r["condition_id"]) in traj_keys]
    if not (partial or quarantined or orphans):
        return rows, summary
    backup = output / "recovery" / f"{family}_{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cases_path, backup / cases_path.name)
    if traj_path.exists():
        shutil.copy2(traj_path, backup / traj_path.name)
    if partial:
        (backup / "partial_csv_line.txt").write_text(partial, encoding="utf-8")
    summary["backup"] = str(backup)
    tmp = cases_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, cases_path)
    if traj_path.exists():
        tmp = traj_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(line + "\n" for line in kept_lines), encoding="utf-8")
        os.replace(tmp, traj_path)
    if orphans:
        with (output / f"{family}_trajectories.orphaned.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("".join(line + "\n" for line in orphans))
    if quarantined:
        path = output / f"{family}_cases.quarantined.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerows([{k: v for k, v in r.items() if k in FIELDS} for r in quarantined])
    return rows, summary


def prior_attempts(path: Path) -> Counter:
    counts: Counter = Counter()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                counts[(record["case_id"], record["condition_id"])] += 1
            except (ValueError, KeyError, TypeError):
                continue
    return counts


def percentile(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 2) if values else None


def resume_command() -> str:
    argv = ["python3", "-B", "-m", "environments.run", *sys.argv[1:]]
    if "--resume" not in argv:
        argv.append("--resume")
    return "PYTHONPATH=src " + " ".join(shlex.quote(a) for a in argv)


def write_report(output: Path, family: str, report: dict) -> None:
    write_json(output / f"{family}_run_report.json", report)
    req = report["requests"]
    lines = [
        f"# Run report: {family} ({report['model']})",
        "",
        f"- Session: `{report['session']}`  started {report['started']}  ended {report['ended']}",
        f"- Status: **{report['status']}**" + (f" — {report['pause_reason']}" if report.get("pause_reason") else ""),
        f"- Records: {report['completed_total']} / {report['expected']} complete "
        f"({report['completed_this_session']} this session); pending {report['pending']}; "
        f"unresolved {len(report['unresolved'])}",
        f"- Requests: {req['requests']} sent, {req['retries']} retried, {req['rate_limited']} rate limited; "
        f"gate wait {req['gate_wait_s']:.0f} s, backoff {req['backoff_wait_s']:.0f} s; "
        f"latency p50 {req['latency_p50_s']} s, p95 {req['latency_p95_s']} s",
        f"- Tokens in new records: prompt {report['tokens']['prompt']:,} "
        f"(cached {report['tokens']['cached']:,}), completion {report['tokens']['completion']:,}",
    ]
    if report["failed_attempts"]["by_kind"]:
        lines.append(f"- Failed attempts (excluded from records): {report['failed_attempts']['by_kind']}; "
                     f"by condition {report['failed_attempts']['by_condition']}")
    if any(v for k, v in report["repair"].items() if k != "backup"):
        lines.append(f"- Repaired on resume: {report['repair']}")
    if report["unresolved"]:
        lines.append("- Unresolved (task, condition): " + ", ".join(
            f"{u['case_id']} {u['condition_id']} ({u['kind']})" for u in report["unresolved"][:20]))
    if "dispatch_tasks" in report:
        lines.append(f"- Session task list: `{report['dispatch_tasks']}`; "
                     f"{report['deferred']} pending pairs were outside this session's selection.")
    if report["status"] == "batch_complete":
        lines.append("- Selected tasks complete. Omit --dispatch-tasks and use --resume for the remaining matrix.")
    elif report["status"] != "complete":
        lines += ["", "Resume with:", "", "```", report["resume_command"], "```"]
    (output / f"{family}_run_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------- run


def schedule_jobs(queries, variants, completed, dispatch_tasks=None):
    """Select this session's work without changing the experiment's task inventory."""
    if dispatch_tasks is not None:
        if not isinstance(dispatch_tasks, list) or not dispatch_tasks or not all(isinstance(t, str) for t in dispatch_tasks):
            raise ValueError("--dispatch-tasks requires a non-empty JSON list of task IDs")
        ids = set(dispatch_tasks)
        unknown = ids - {q["id"] for q in queries}
        if unknown or len(ids) != len(dispatch_tasks):
            raise ValueError(f"Unknown or duplicate dispatch task IDs (unknown: {sorted(unknown)})")
    jobs = deque((raw, condition) for raw in queries
                 if dispatch_tasks is None or raw["id"] in ids
                 for condition in variants if (raw["id"], condition) not in completed)
    deferred = len(queries) * len(variants) - len(completed) - len(jobs)
    return jobs, deferred


def run_family(*, family, args, driver, config, settings, monitor, policy, session) -> str:
    structural = family.startswith("structural")
    queries = read_json(args.data / family / "queries.json")
    if args.tasks:
        selected = read_json(args.tasks)
        by_id = {raw["id"]: raw for raw in queries}
        queries = [by_id[task_id] for task_id in selected]
    if args.limit is not None:
        queries = queries[: args.limit]
    variants = STRUCTURAL if structural else SEMANTIC
    if args.variants:
        variants = tuple(args.variants.split(","))
    allowed = ALL_VARIANT_IDS if structural else SEMANTIC
    for condition in variants:
        variant, options = parse_condition(condition)
        if variant not in allowed:
            raise ValueError(f"Choose {family} variants from {', '.join(allowed)}")
        if not structural and options["stage_descriptions"] != "generic":
            raise ValueError("+explicit-stages applies to structural chains only")
    suite = read_json(args.data / family / "registry.json").get("suite", "l3") if structural else "semantic"
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_path = output_dir / f"{family}_cases.csv"
    traj_path = output_dir / f"{family}_trajectories.jsonl"

    if cases_path.exists() and not args.resume:
        with cases_path.open(encoding="utf-8") as stream:
            if sum(1 for _ in stream) > 1:
                raise FileExistsError(f"{cases_path} already exists; use --resume or a new --output directory")
    # Check the protocol before touching any record file.
    has_records = False
    if cases_path.exists():
        with cases_path.open(encoding="utf-8") as stream:
            has_records = sum(1 for _ in stream) > 1
    protocol = build_protocol(family=family, suite=suite, args=args, settings=settings, config=config,
                              variants=variants, task_ids=[raw["id"] for raw in queries])
    ensure_protocol(output_dir / f"{family}_protocol.json", protocol, has_records=has_records)
    existing, repair = repair_records(family=family, output=output_dir, check_trajectories=args.save_trajectories)
    if any(v for k, v in repair.items() if k != "backup"):
        print(f"[{family}] repaired records before resuming: {repair}", flush=True)

    completed = {(r["case_id"], r["condition_id"]) for r in existing}
    jobs, deferred = schedule_jobs(queries, variants, completed,
                                   read_json(args.dispatch_tasks) if args.dispatch_tasks else None)
    expected = len(queries) * len(variants)
    evaluator = Evaluator() if structural else StatefulEvaluator()
    registries = {
        mode: load_registry(family, args.data, mode) if structural else load_registry(family, args.data)
        for mode in ("generic", "explicit")
    }
    failed_log = EventLog(output_dir / f"{family}_failed_attempts.jsonl")
    attempts = prior_attempts(output_dir / f"{family}_failed_attempts.jsonl")
    print(f"[{family}] {len(completed)}/{expected} already recorded; {len(jobs)} to run "
          f"with {args.workers} workers (session {session})", flush=True)

    def execute(raw, condition, attempt):
        variant, options = parse_condition(condition)
        registry = registries[options["stage_descriptions"]]
        case = query_case_from_dict(raw)
        render = render_agent_messages if structural else render_stateful_agent_messages
        messages = render(registry, case)
        resolution = (get_variant if structural else get_stateful_variant)(variant).resolve(
            registry, case, seed=registry.seed
        )
        visible = frozenset(resolution.visible_operation_ids)
        target_steps = registry.get_base(case.expected_call.canonical_operation_id).decomposition.steps if structural else ()
        gold_visible = structural and case.expected_call.canonical_operation_id in visible
        prefix_k = 0 if (not structural or gold_visible) else executable_prefix_length(target_steps, visible)
        reachable_by_visibility = gold_visible or (structural and set(target_steps) <= visible)
        case_config = dataclasses.replace(config, rejection_feedback=options["rejection_feedback"])
        if structural and args.budget_rule == "matched-remaining" and not reachable_by_visibility:
            case_config = dataclasses.replace(
                case_config,
                max_model_turns=max(config.max_model_turns, prefix_k + REMAINING_TURNS),
                max_environment_calls=max(config.max_environment_calls, prefix_k + REMAINING_CALLS),
            )
        session_env = EnvironmentSession(
            registry,
            case,
            visible_operation_ids=resolution.visible_operation_ids,
            **({} if structural else {"execution_failures": resolution.execution_failures()}),
        )
        per_case = isinstance(driver, (DeepInferChatDriver, OpenAIResponsesDriver, AnthropicMessagesDriver))
        case_driver = driver.with_user_id(f"avabench:{family}:{case.id}:{condition}") if per_case else driver
        stats = case_driver.stats if per_case else None
        result = AgentHarness(case_config).run(
            case=case,
            driver=case_driver,
            messages=messages,
            environment_tools=render_agent_tools(registry, resolution.visible_operation_ids),
            session=session_env,
        )
        if result.infrastructure_error:
            raise InteractionFailed(
                (stats.failure_kind if stats is not None and stats.failure_kind else TRANSIENT),
                result.infrastructure_error,
                status=stats.failure_status if stats is not None else None,
                turns=result.model_turns,
                usage=result.usage,
                events=result.events,
                stats=stats,
            )
        evaluation = evaluator.evaluate(
            registry,
            case,
            run=result,
            **(
                {"visible_operation_ids": resolution.visible_operation_ids}
                if structural
                else {"resolution": resolution}
            ),
        ).to_dict()
        row = {key: "" for key in FIELDS}
        row.update(
            family=family,
            suite=suite,
            model=args.model,
            case_id=case.id,
            domain=case.domain,
            pair_id=raw["hidden_metadata"].get("pair_id", ""),
            variant_id=variant,
            condition_id=condition,
            stage_descriptions=options["stage_descriptions"],
            rejection_feedback=options["rejection_feedback"],
            termination_reason=result.termination_reason,
            model_turns=result.model_turns,
            environment_calls=result.environment_call_count,
            restarts=result.restart_count,
            max_model_turns=case_config.max_model_turns,
            max_environment_calls=case_config.max_environment_calls,
            executable_prefix_k=prefix_k if structural else "",
            visible_operation_count=len(resolution.visible_operation_ids),
            outcome_success=int(evaluation["outcome_success"]),
            unavailable_correct=int(bool(evaluation["unavailable_correct"])),
            reachability=evaluation["reachability"]["status"],
        )
        row["behavior_correct"] = (
            row["outcome_success"] if row["reachability"] == "reachable" else row["unavailable_correct"]
        )
        row.update({k: result.usage.get(k, "") for k in ("prompt_tokens", "completion_tokens", "total_tokens")})
        row.update({k: int(v) if isinstance(v, bool) else v for k, v in evaluation.get("state_metrics", {}).items()})
        roles = (
            structural_roles(target_steps, case.expected_call.canonical_operation_id)
            if structural
            else semantic_roles(
                target_operation_id=resolution.target_operation_id,
                decoy_operation_id=resolution.decoy_operation_id,
                observer_operation_ids=resolution.nuisance_operation_ids,
            )
        )
        row.update(commitment_metrics(result.events, roles))
        row["terminal_outcome"] = terminal_outcome(
            termination_reason=result.termination_reason,
            reachability=row["reachability"],
            outcome_success=bool(row["outcome_success"]),
            rejected_finish_count=row["rejected_finish_count"],
        )
        row.update(
            attempt=attempt,
            request_retries=stats.retries if stats is not None else "",
            rate_limit_wait_s=round(stats.gate_wait_s, 1) if stats is not None else "",
            prompt_cached_tokens=cached_prompt_tokens(result.events),
            run_session=session,
        )
        trace = {
            "case_id": case.id, "variant_id": variant, "condition_id": condition,
            "events": result.events, "evaluation": evaluation,
            "attempt": attempt, "run_session": session,
            "request_latencies_s": list(stats.latencies_s) if stats is not None else None,
        }
        return row, trace, stats

    # ----------------------------------------------------------- scheduling and commits
    write_lock = threading.Lock()
    cond = threading.Condition()
    state = {"in_flight": 0, "completed": 0}
    session_failures: Counter = Counter()
    failures_by_kind: Counter = Counter()
    failures_by_condition: Counter = Counter()
    unresolved: dict = {}
    agg = {"requests": 0, "retries": 0, "rate_limited": 0, "gate_wait_s": 0.0, "backoff_wait_s": 0.0}
    latencies: list = []
    tokens = Counter()
    started = now_iso()

    new_file = not cases_path.exists() or cases_path.stat().st_size == 0
    cases_stream = cases_path.open("w" if new_file else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(cases_stream, fieldnames=FIELDS, extrasaction="ignore")
    if new_file:
        writer.writeheader()
        cases_stream.flush()
    traj_stream = traj_path.open("a", encoding="utf-8") if args.save_trajectories else None

    def account(stats):
        if stats is None:
            return
        with write_lock:
            agg["requests"] += stats.requests
            agg["retries"] += stats.retries
            agg["rate_limited"] += stats.rate_limited
            agg["gate_wait_s"] += stats.gate_wait_s
            agg["backoff_wait_s"] += stats.backoff_wait_s
            latencies.extend(stats.latencies_s)

    def commit(row, trace):
        with write_lock:
            if traj_stream is not None:
                traj_stream.write(json.dumps(trace) + "\n")
                traj_stream.flush()
                os.fsync(traj_stream.fileno())
            writer.writerow(row)
            cases_stream.flush()
            os.fsync(cases_stream.fileno())
            state["completed"] += 1
            tokens["prompt"] += int(row["prompt_tokens"] or 0)
            tokens["completion"] += int(row["completion_tokens"] or 0)
            tokens["cached"] += int(row["prompt_cached_tokens"] or 0)

    def next_job():
        with cond:
            while True:
                if monitor.paused.is_set():
                    return None
                if jobs:
                    state["in_flight"] += 1
                    return jobs.popleft()
                if state["in_flight"] == 0:
                    return None
                cond.wait(timeout=1.0)

    def finish_job(requeue):
        with cond:
            state["in_flight"] -= 1
            if requeue is not None:
                jobs.append(requeue)
            cond.notify_all()

    def handle_failure(job, failure: InteractionFailed):
        raw, condition = job
        key = (raw["id"], condition)
        with write_lock:
            attempts[key] += 1
            attempt_no = attempts[key]
            failures_by_kind[failure.kind] += 1
            failures_by_condition[condition] += 1
        stats = failure.stats
        failed_log.write({
            "time": now_iso(), "session": session, "family": family, "model": args.model,
            "case_id": raw["id"], "condition_id": condition, "attempt": attempt_no,
            "kind": failure.kind, "status": failure.status, "message": str(failure.message)[:2000],
            "turns_completed": failure.turns, "usage": failure.usage,
            "request_stats": None if stats is None else {
                "requests": stats.requests, "retries": stats.retries, "rate_limited": stats.rate_limited,
                "errors": stats.errors[-10:]},
            "traceback": failure.trace, "events": failure.events,
        })
        print(f"FAILED[{failure.kind}] {family} {raw['id']} {condition} (attempt {attempt_no}): "
              f"{str(failure.message)[:200]}", flush=True)
        if failure.kind in PLATFORM_KINDS:
            return job  # the run is pausing; the job stays pending without using an attempt
        if failure.kind == "internal":
            unresolved[key] = failure.kind
            monitor.pause(f"internal error on {raw['id']} {condition}: {str(failure.message)[:300]}")
            return None
        session_failures[key] += 1
        monitor.record_interaction(False)
        if session_failures[key] >= policy.max_interaction_attempts:
            unresolved[key] = failure.kind
            return None
        return job

    def worker():
        while True:
            job = next_job()
            if job is None:
                return
            raw, condition = job
            requeue = None
            try:
                row, trace, stats = execute(raw, condition, attempts[(raw["id"], condition)] + 1)
            except InteractionFailed as failure:
                account(failure.stats)
                requeue = handle_failure(job, failure)
            except Exception as exc:  # code or data problem: stop instead of recording it
                requeue = handle_failure(job, InteractionFailed("internal", repr(exc), trace=traceback.format_exc()))
            else:
                account(stats)
                commit(row, trace)
                monitor.record_interaction(True)
                print(f"{family} {raw['id']} {condition}: {row['termination_reason']} "
                      f"({row['first_commitment'] or '-'})", flush=True)
            finally:
                finish_job(requeue)

    threads = [threading.Thread(target=worker, name=f"{family}-worker-{i}", daemon=True)
               for i in range(max(1, args.workers))]
    try:
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            for thread in threads:
                thread.join(timeout=0.5)
    finally:
        cases_stream.close()
        if traj_stream is not None:
            traj_stream.close()

    # Workers leave jobs pending only when the run paused.
    pending = [(raw["id"], condition) for raw, condition in jobs]
    status = "paused" if pending else ("incomplete" if unresolved else ("batch_complete" if deferred else "complete"))
    report = {
        "family": family, "model": args.model, "session": session, "started": started, "ended": now_iso(),
        "status": status, "pause_reason": monitor.reason if monitor.paused.is_set() else None,
        "expected": expected, "completed_total": len(completed) + state["completed"],
        "completed_this_session": state["completed"], "pending": len(pending) + deferred,
        "unresolved": [{"case_id": k[0], "condition_id": k[1], "kind": v} for k, v in sorted(unresolved.items())],
        "failed_attempts": {"by_kind": dict(failures_by_kind), "by_condition": dict(failures_by_condition)},
        "requests": {**{k: round(v, 1) if isinstance(v, float) else v for k, v in agg.items()},
                     "latency_p50_s": percentile(latencies, 0.5), "latency_p95_s": percentile(latencies, 0.95),
                     "latency_mean_s": round(statistics.mean(latencies), 2) if latencies else None},
        "tokens": {"prompt": tokens["prompt"], "cached": tokens["cached"], "completion": tokens["completion"]},
        "repair": repair, "policy": policy.to_dict(), "workers": args.workers, "timeout_s": args.timeout,
        "resume_command": resume_command(),
    }
    if args.dispatch_tasks:
        report.update(dispatch_tasks=str(args.dispatch_tasks), deferred=deferred)
    write_report(output_dir, family, report)
    print(f"[{family}] {status}: {report['completed_total']}/{expected} recorded, "
          f"{report['pending']} pending, {len(unresolved)} unresolved; failed attempts {dict(failures_by_kind)}"
          + (f"; paused: {monitor.reason}" if monitor.paused.is_set() else ""), flush=True)
    print(f"[{family}] report: {output_dir / (family + '_run_report.md')}", flush=True)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--family", choices=["both", "structural", "structural_l4", "semantic"], default="both"
    )
    parser.add_argument("--base-url", default=os.environ.get("AVABENCH_API_BASE"))
    parser.add_argument(
        "--provider",
        choices=["DeepInfer", "SiliconFlow", "DeepSeek", "OpenAI-compatible", "vLLM", "OpenAI-Responses", "Anthropic-Messages"],
    )
    parser.add_argument("--reasoning-effort", default="medium",
                        help="OpenAI-Responses: reasoning.effort; Anthropic-Messages: adaptive-thinking effort")
    parser.add_argument("--reasoning-summary", default=None, help="OpenAI-Responses: reasoning.summary (e.g. auto)")
    parser.add_argument("--service-tier", default="flex", help="OpenAI-Responses: flex (50%% price) or default")
    parser.add_argument("--cost-cap", type=float, help="OpenAI-Responses: pause once this many USD are spent")
    parser.add_argument("--cost-file", default=str(ROOT / "outputs/.openai_cost.json"),
                        help="OpenAI-Responses: spend shared by every run on the key")
    parser.add_argument("--top-p", type=float, help="vLLM: top_p sent with every request")
    parser.add_argument("--top-k", type=int, help="vLLM: top_k sent with every request")
    parser.add_argument("--serving-note", default=None,
                        help="vLLM: serving setup recorded in the protocol (weights, precision, engine version)")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--tasks", type=Path, help="JSON list of task IDs to run (e.g. pilot_tasks.json)")
    parser.add_argument("--dispatch-tasks", type=Path, help="Only schedule these task IDs this session; keep the "
                        "full experiment protocol so --resume without this flag can finish the matrix")
    parser.add_argument(
        "--variants", help="Comma-separated condition IDs (variant[+modifier]); use with one --family"
    )
    parser.add_argument("--budget-rule", choices=["fixed", "matched-remaining"], default="fixed")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-tokens", type=int,
                        help="output token cap per turn (default: max_tokens in api_settings.json, else 16384)")
    parser.add_argument("--stream", action="store_true",
                        help="stream responses (DeepInfer); --timeout then bounds the silence between chunks")
    parser.add_argument("--request-deadline", type=float, default=10800,
                        help="with --stream: seconds a single streamed request may take in total")
    parser.add_argument("--timeout", type=float, default=1800,
                        help="seconds per HTTP request (a 16K-token turn at ~15 tok/s takes ~1,100 s); "
                             "with --stream, seconds without a new chunk")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-trajectories", action="store_true")
    resilience = parser.add_argument_group("rate limiting and retries (DeepInfer)")
    resilience.add_argument("--rpm", type=float, default=70, help="requests per minute shared through --rate-file")
    resilience.add_argument("--rate-file", default=str(ROOT / "outputs/.deepinfer_rate.json"),
                            help="state file shared by every run on the same key ('none' = this process only)")
    resilience.add_argument("--retry-window", type=float, default=3600,
                            help="seconds a single request may keep failing before the run pauses")
    resilience.add_argument("--backoff-base", type=float, default=10)
    resilience.add_argument("--backoff-max", type=float, default=300)
    resilience.add_argument("--rate-limit-pause-after", type=float, default=600,
                            help="pause when rate limited with no successful request for this many seconds")
    resilience.add_argument("--max-interaction-attempts", type=int, default=3)
    resilience.add_argument("--pause-consecutive-failures", type=int, default=5)
    args = parser.parse_args()
    if args.dispatch_tasks and (args.family == "both" or args.tasks or args.limit is not None):
        parser.error("--dispatch-tasks requires one family and cannot be combined with --tasks or --limit")
    if not args.base_url or not os.environ.get("AVABENCH_API_KEY"):
        parser.error("Set AVABENCH_API_BASE and AVABENCH_API_KEY, or pass --base-url")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.variants and args.family == "both":
        parser.error("--variants requires a single --family")
    settings = next(
        (
            s.copy()
            for s in read_json(ROOT / "environments/api_settings.json")
            if s["model"] == args.model
        ),
        {"provider": "OpenAI-compatible", "temperature": 0.0},
    )
    if args.provider:
        settings["provider"] = args.provider
    if args.temperature is not None:
        settings["temperature"] = args.temperature
    if args.max_tokens is None:
        args.max_tokens = int(settings.get("max_tokens") or MAX_TOKENS)
    if settings["provider"] == "vLLM":
        # Supported self-hosted models only; record the sampling actually sent.
        profile = get_vllm_profile(args.model)
        args.top_p = profile.top_p if args.top_p is None else args.top_p
        args.top_k = profile.top_k if args.top_k is None else args.top_k
    args.output = args.output or ROOT / "outputs/behavior" / args.model.replace("/", "--")
    args.output.mkdir(parents=True, exist_ok=True)

    policy = RetryPolicy(
        rpm=args.rpm,
        retry_window_s=args.retry_window,
        backoff_base_s=args.backoff_base,
        backoff_max_s=args.backoff_max,
        rate_limit_pause_after_s=args.rate_limit_pause_after,
        max_interaction_attempts=args.max_interaction_attempts,
        pause_consecutive_failures=args.pause_consecutive_failures,
    )
    monitor = HealthMonitor(policy)
    rate_file = None if args.rate_file.lower() == "none" else args.rate_file
    resilience_ctx = Resilience(
        policy=policy,
        gate=RateGate(policy.rpm, state_path=rate_file, window_s=policy.window_s),
        monitor=monitor,
        log=EventLog(args.output / "request_retries.jsonl"),
    )
    driver = make_driver(args, settings, resilience_ctx)
    config = HarnessConfig(temperature=settings["temperature"], model_seed=None)
    session = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
    write_json(
        args.output / "settings.json",
        {
            "model": args.model,
            "provider": settings["provider"],
            "base_url": args.base_url,
            "temperature": config.temperature,
            "budget_rule": args.budget_rule,
            "conditions": args.variants,
            "tasks": str(args.tasks) if args.tasks else None,
            "harness": config.__dict__,
            "max_tokens": args.max_tokens,
            "transport": "stream" if args.stream else "non-stream",
            "note": "last invocation only; see <family>_protocol.json and run_sessions.jsonl",
        },
    )
    sessions = EventLog(args.output / "run_sessions.jsonl")
    sessions.write({
        "event": "start", "session": session, "time": now_iso(), "pid": os.getpid(), "argv": sys.argv[1:],
        "family": args.family, "workers": args.workers, "timeout_s": args.timeout, "policy": policy.to_dict(),
        "rate_file": rate_file, "code_sha256": code_fingerprint(),
    })

    def on_signal(signum, _frame):
        monitor.pause(f"interrupted by signal {signum}")
        # a second signal ends the process immediately; records stay consistent
        signal.signal(signum, signal.SIG_DFL)

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    statuses = {}
    for family in (["structural", "semantic"] if args.family == "both" else [args.family]):
        statuses[family] = run_family(
            family=family, args=args, driver=driver, config=config, settings=settings,
            monitor=monitor, policy=policy, session=session,
        )
        if statuses[family] == "paused":
            break
    code = EXIT_PAUSED if "paused" in statuses.values() else (
        EXIT_INCOMPLETE if "incomplete" in statuses.values() else EXIT_OK)
    sessions.write({"event": "end", "session": session, "time": now_iso(), "statuses": statuses,
                    "pause_reason": monitor.reason, "exit_code": code})
    if code == EXIT_PAUSED:
        print(f"Run paused ({monitor.reason}). Resume with:\n  {resume_command()}", flush=True)
    sys.exit(code)


if __name__ == "__main__":
    main()
