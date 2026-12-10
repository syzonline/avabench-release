"""Concurrency sweep of the real AvaBench workload against the local vLLM server.

For each worker count W: run environments/run.py (vLLM provider, the full-run
settings) on a domain-balanced task list into a throwaway directory for --minutes,
sampling the server's /metrics every 10 s; then stop the run and wait until the
server is idle.  Writes <out>/metrics.jsonl and <out>/summary.json.

This sweep chose the paper configuration (bf16 + MTP3; 8/8/12 workers for
L4/L3/semantic).  Higher concurrency thrashes the prefix cache once the KV cache is full, so the best
level is where prefix hits stay near 80% with no preemption.

Usage (on the server, from the repository root, server running):
  python3 environments/serving/stress_vllm.py --levels 8,12,16 --minutes 9 \
      --tasks TASKS.json --out outputs/vllm_stress/base
"""
import argparse, csv, json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
METRICS = "http://127.0.0.1:8000/metrics"  # --base-url changes it
L4 = ("sub-operations,sub-operations-first-only,sub-operations-no-second,sub-operations-no-third,"
      "sub-operations-first-two,sub-operations-no-last,sub-operations-no-last+explicit-stages,"
      "sub-operations-no-last+informative-rejection")
WANT = {
    "vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv", "vllm:generation_tokens_total": "gen",
    "vllm:prompt_tokens_total": "prompt", "vllm:prefix_cache_hits_total": "hit",
    "vllm:prefix_cache_queries_total": "query", "vllm:num_preemptions_total": "preempt",
    "vllm:spec_decode_num_accepted_tokens_total": "spec_acc", "vllm:spec_decode_num_draft_tokens_total": "spec_draft",
}


def scrape():
    out = {v: 0.0 for v in WANT.values()}
    text = urllib.request.urlopen(METRICS, timeout=10).read().decode()
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in WANT:
            out[WANT[name]] += float(line.rsplit(" ", 1)[1])
    return out


def rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run_level(w, a, out, log):
    d = out / f"w{w}"
    cmd = [sys.executable, "-B", "-m", "environments.run", "--model", a.model, "--provider", "vLLM",
           "--base-url", a.base_url, "--family", a.family, "--variants", a.variants,
           "--budget-rule", "matched-remaining", "--save-trajectories", "--max-tokens", "49152",
           "--stream", "--timeout", "600", "--request-deadline", "10800", "--workers", str(w),
           "--rpm", "1000000", "--rate-file", "none",
           "--serving-note", a.note, "--tasks", a.tasks, "--output", str(d)]
    env = dict(os.environ, PYTHONPATH="src", AVABENCH_API_KEY="EMPTY")
    started = time.time()
    with (out / f"w{w}.log").open("w") as lf:
        proc = subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        while time.time() - started < a.minutes * 60 and proc.poll() is None:
            m = scrape()
            m.update(t=time.time(), w=w, el=time.time() - started,
                     done=len(rows(d / f"{a.family}_cases.csv")))
            log.write(json.dumps(m) + "\n"); log.flush()
            time.sleep(10)
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT); time.sleep(15)
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT); time.sleep(5)
            if proc.poll() is None:
                proc.kill()
        proc.wait()
    # wait until aborted requests have drained
    for _ in range(60):
        m = scrape()
        if m["running"] == 0 and m["waiting"] == 0:
            break
        time.sleep(5)


def summarize(samples, a):
    res = {}
    for w in sorted({s["w"] for s in samples}):
        s = [x for x in samples if x["w"] == w and x["el"] >= a.warmup * 60]
        if len(s) < 2:
            continue
        a0, a1 = s[0], s[-1]
        dt = a1["t"] - a0["t"]
        gen = (a1["gen"] - a0["gen"]) / dt
        prompt = (a1["prompt"] - a0["prompt"]) / dt
        hit = (a1["hit"] - a0["hit"]) / max(1.0, a1["query"] - a0["query"])
        running = sum(x["running"] for x in s) / len(s)
        res[w] = {
            "gen_tok_s": round(gen, 1), "prompt_tok_s": round(prompt, 1),
            "uncached_prompt_tok_s": round(prompt * (1 - hit), 1), "prefix_hit": round(hit, 3),
            "running_mean": round(running, 1), "waiting_mean": round(sum(x["waiting"] for x in s) / len(s), 1),
            "kv_mean": round(sum(x["kv"] for x in s) / len(s), 3), "kv_max": round(max(x["kv"] for x in s), 3),
            "preemptions": a1["preempt"] - a0["preempt"],
            "per_stream_tok_s": round(gen / running, 1) if running else None,
            "interactions_in_window": a1["done"] - a0["done"], "window_min": round(dt / 60, 1),
            "spec_accept": round((a1["spec_acc"] - a0["spec_acc"]) / max(1.0, a1["spec_draft"] - a0["spec_draft"]), 3),
        }
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--levels", required=True)
    p.add_argument("--minutes", type=float, default=12)
    p.add_argument("--warmup", type=float, default=4)
    p.add_argument("--family", default="structural_l4")
    p.add_argument("--variants", default=L4)
    p.add_argument("--tasks", required=True)
    p.add_argument("--note", default="vllm 0.34.0 bf16 stress")
    p.add_argument("--model", default="qwen3.5-27b")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    global METRICS
    METRICS = a.base_url.rstrip("/") + "/metrics"
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "metrics.jsonl").open("a") as log:
        for w in [int(x) for x in a.levels.split(",")]:
            print(f"== level {w} start {time.strftime('%H:%M:%S')}", flush=True)
            run_level(w, a, a.out, log)
            samples = [json.loads(l) for l in (a.out / "metrics.jsonl").open()]
            summary = summarize(samples, a)
            (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
            print(json.dumps({w: summary.get(w)}), flush=True)
    print("STRESS_DONE", flush=True)


if __name__ == "__main__":
    main()
