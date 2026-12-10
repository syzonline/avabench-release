"""Offline tests for request resilience and record integrity.

Run from the repository root:  PYTHONPATH=src python3 -B -m unittest tests.test_resilience -v

A local HTTP server plays the DeepInfer endpoint.  Its script decides, per
request, whether to answer with a valid tool call (always ``harness_unavailable``)
or with a failure (429, 5xx, 400, 403, malformed body, slow response).
"""

from __future__ import annotations

import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from envtoolbench.v2.agent_harness import HarnessConfig  # noqa: E402
from envtoolbench.v2.deepinfer import DeepInferChatDriver  # noqa: E402
from envtoolbench.v2.provider_resilience import (  # noqa: E402
    FATAL,
    PAUSED,
    RATE_LIMITED,
    REQUEST_INVALID,
    RETRY_EXHAUSTED,
    TRANSIENT,
    EventLog,
    HealthMonitor,
    ProviderFailure,
    RateGate,
    Resilience,
    RetryPolicy,
    classify_failure,
)

MODEL = "glm-5.3"
L4_CONDITIONS = "sub-operations-no-last,sub-operations-first-two"


def ok_body(model: str) -> bytes:
    return json.dumps({
        "id": "resp-test", "model": model,
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": "", "reasoning_content": "The final step is missing.",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {
                "name": "harness_unavailable",
                "arguments": json.dumps({"reason": "The required final step is not available."})}}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                  "prompt_tokens_details": {"cached_tokens": 64}},
    }).encode()


def sse_events(model: str, mode: str = "ok"):
    """SSE lines for a streamed answer; mode 'cut' ends early, 'error' sends an error chunk."""
    base = {"id": "resp-stream", "model": model, "object": "chat.completion.chunk"}
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "The final step "}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "is missing."}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                            "function": {"name": "harness_unavailable"}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"reason": '}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {
            "arguments": '"The required final step is not available."}'}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}},
    ]
    if mode == "cut":
        chunks = chunks[:4]
    if mode == "error":
        chunks = chunks[:2] + [{"error": {"message": "upstream reset"}}]
    lines = [b"data: " + json.dumps({**base, **c}).encode() + b"\n\n" for c in chunks]
    if mode == "ok":
        lines.append(b"data: [DONE]\n\n")
    return lines


class FakeAPI:
    """Scripted endpoint. ``script(user_id, n)`` returns None (answer normally) or a
    tuple (status, headers, body, delay_s); n counts this user_id's requests."""

    def __init__(self, script=None):
        self.script = script or (lambda user_id, n: None)
        self.counts: Counter = Counter()
        self.lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                user = body.get("user_id", "")
                with api.lock:
                    api.counts[user] += 1
                    n = api.counts[user]
                action = api.script(user, n)
                if body.get("stream") and (action is None or action[0] == "stream"):
                    mode = "ok" if action is None else action[1]
                    gap = 0 if action is None else action[2]
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        for line in sse_events(body["model"], mode):
                            self.wfile.write(line)
                            self.wfile.flush()
                            if gap:
                                time.sleep(gap)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                if action is None:
                    status, headers, payload, delay = 200, {}, ok_body(body["model"]), 0
                else:
                    status, headers, payload, delay = action
                if delay:
                    time.sleep(delay)
                try:
                    self.send_response(status)
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


def error(status, message="error", headers=None, delay=0):
    return status, headers or {}, json.dumps({"error": {"message": message}}).encode(), delay


def fast_policy(**overrides):
    values = dict(rpm=1000, retry_window_s=5, backoff_base_s=0.05, backoff_max_s=0.1,
                  rate_limit_default_wait_s=0.2, rate_limit_jitter_s=0.05)
    values.update(overrides)
    return RetryPolicy(**values)


def make_driver(url, policy, timeout=5.0, stream=False):
    monitor = HealthMonitor(policy)
    resilience = Resilience(policy=policy, gate=RateGate(policy.rpm, window_s=policy.window_s), monitor=monitor)
    driver = DeepInferChatDriver(model=MODEL, endpoint=url + "/v1/chat/completions", api_key="test",
                                 thinking_mode="enabled", timeout=timeout, resilience=resilience, stream=stream)
    return driver.with_user_id("unit"), monitor


def generate(driver):
    return driver.generate(messages=[{"role": "user", "content": "hi"}], tools=(), config=HarnessConfig())


# ------------------------------------------------------------------- unit level


class ClassifyTests(unittest.TestCase):
    def http_error(self, code, body="{}", headers=None):
        import email.message
        import io
        msg = email.message.Message()
        for key, value in (headers or {}).items():
            msg[key] = value
        return urllib.error.HTTPError("http://x", code, "err", msg, io.BytesIO(body.encode()))

    def test_status_classes(self):
        self.assertEqual(classify_failure(self.http_error(429, headers={"Retry-After": "53"})).retry_after, 53.0)
        body = json.dumps({"error": {"details": {"retry_after": 12}}})
        failure = classify_failure(self.http_error(429, body))
        self.assertEqual((failure.kind, failure.retry_after), (RATE_LIMITED, 12.0))
        for code, kind in ((503, TRANSIENT), (500, TRANSIENT), (408, TRANSIENT), (400, REQUEST_INVALID),
                           (422, REQUEST_INVALID), (401, FATAL), (403, FATAL), (404, FATAL)):
            self.assertEqual(classify_failure(self.http_error(code)).kind, kind, code)
        self.assertEqual(classify_failure(socket.timeout("timed out")).kind, TRANSIENT)
        self.assertEqual(classify_failure(urllib.error.URLError(socket.timeout("timed out"))).kind, TRANSIENT)
        self.assertEqual(classify_failure(ConnectionResetError()).kind, TRANSIENT)


class RateGateTests(unittest.TestCase):
    def test_shared_file_limits_two_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "rate.json"
            gates = [RateGate(5, state_path=state, window_s=1.0), RateGate(5, state_path=state, window_s=1.0)]
            grants, lock = [], threading.Lock()

            def take(gate):
                gate.acquire()
                with lock:
                    grants.append(time.time())

            threads = [threading.Thread(target=take, args=(gates[i % 2],)) for i in range(12)]
            start = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            grants.sort()
            # 12 requests at 5 per second need at least two full windows
            self.assertGreaterEqual(time.time() - start, 1.9)
            for i in range(len(grants) - 5):
                self.assertGreaterEqual(grants[i + 5] - grants[i], 0.99)

    def test_cooldown_is_shared(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "rate.json"
            a, b = RateGate(100, state_path=state), RateGate(100, state_path=state)
            a.cooldown(0.6)
            start = time.time()
            b.acquire()
            self.assertGreaterEqual(time.time() - start, 0.5)


class DriverRetryTests(unittest.TestCase):
    def test_transient_failures_are_retried_in_place(self):
        steps = {1: error(503), 2: (200, {}, b"not json", 0), 3: (200, {}, b'{"choices": []}', 0)}
        with FakeAPI(lambda user, n: steps.get(n)) as api:
            driver, monitor = make_driver(api.url, fast_policy())
            turn = generate(driver)
        self.assertEqual(turn.tool_calls[0]["function"]["name"], "harness_unavailable")
        self.assertEqual((driver.stats.requests, driver.stats.retries), (4, 3))
        self.assertFalse(monitor.paused.is_set())

    def test_rate_limit_waits_for_retry_after(self):
        steps = {1: error(429, headers={"Retry-After": "1"})}
        with FakeAPI(lambda user, n: steps.get(n)) as api:
            driver, monitor = make_driver(api.url, fast_policy())
            start = time.time()
            generate(driver)
        self.assertGreaterEqual(time.time() - start, 1.0)
        self.assertEqual(driver.stats.rate_limited, 1)
        self.assertGreaterEqual(driver.stats.gate_wait_s, 0.9)

    def test_slow_response_times_out_then_retries(self):
        steps = {1: (200, {}, b"{}", 1.5)}
        with FakeAPI(lambda user, n: steps.get(n)) as api:
            driver, _ = make_driver(api.url, fast_policy(), timeout=0.5)
            generate(driver)
        self.assertEqual(driver.stats.retries, 1)
        self.assertIn("timeout", driver.stats.errors[0]["message"])

    def test_invalid_request_fails_without_retry(self):
        with FakeAPI(lambda user, n: error(400, "bad request")) as api:
            driver, monitor = make_driver(api.url, fast_policy())
            with self.assertRaises(ProviderFailure) as ctx:
                generate(driver)
            self.assertEqual(api.counts["unit"], 1)
        self.assertEqual(ctx.exception.kind, REQUEST_INVALID)
        self.assertFalse(monitor.paused.is_set())

    def test_fatal_error_pauses(self):
        with FakeAPI(lambda user, n: error(403, "model_not_available")) as api:
            driver, monitor = make_driver(api.url, fast_policy())
            with self.assertRaises(ProviderFailure):
                generate(driver)
        self.assertTrue(monitor.paused.is_set())
        self.assertEqual(driver.stats.failure_kind, FATAL)

    def test_retry_window_exhaustion_pauses(self):
        with FakeAPI(lambda user, n: error(503)) as api:
            driver, monitor = make_driver(api.url, fast_policy(retry_window_s=0.5))
            with self.assertRaises(ProviderFailure):
                generate(driver)
        self.assertTrue(monitor.paused.is_set())
        self.assertEqual(driver.stats.failure_kind, RETRY_EXHAUSTED)

    def test_no_request_after_pause(self):
        with FakeAPI() as api:
            driver, monitor = make_driver(api.url, fast_policy())
            monitor.pause("test")
            with self.assertRaises(RuntimeError):
                generate(driver)
            self.assertEqual(sum(api.counts.values()), 0)
        self.assertEqual(driver.stats.failure_kind, PAUSED)


class StreamTests(unittest.TestCase):
    def test_stream_matches_non_stream_message(self):
        with FakeAPI() as api:
            streamed, _ = make_driver(api.url, fast_policy(), stream=True)
            plain, _ = make_driver(api.url, fast_policy())
            a, b = generate(streamed), generate(plain)
        self.assertEqual(a.tool_calls, b.tool_calls)
        self.assertEqual(a.assistant_message["reasoning_content"], b.assistant_message["reasoning_content"])
        self.assertEqual(a.assistant_message["tool_calls"][0]["function"],
                         b.assistant_message["tool_calls"][0]["function"])
        self.assertIsNone(a.assistant_message["content"])
        self.assertEqual(a.usage["completion_tokens"], 10)

    def test_broken_streams_are_retried(self):
        for action in (("stream", "cut", 0), ("stream", "error", 0), ("stream", "ok", 1.0)):
            steps = {1: action}
            with FakeAPI(lambda user, n: steps.get(n)) as api:
                driver, monitor = make_driver(api.url, fast_policy(), timeout=0.5, stream=True)
                turn = generate(driver)
            self.assertEqual(turn.tool_calls[0]["function"]["name"], "harness_unavailable", action)
            self.assertEqual(driver.stats.retries, 1, action)
            self.assertFalse(monitor.paused.is_set())


# --------------------------------------------------------------------- runner level


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, url, *extra, variants=L4_CONDITIONS, limit="2"):
        cmd = [sys.executable, "-B", "-m", "environments.run", "--model", MODEL, "--provider", "DeepInfer",
               "--base-url", url, "--family", "structural_l4", "--variants", variants,
               *(["--limit", limit] if limit is not None else []),
               "--budget-rule", "matched-remaining", "--save-trajectories", "--workers", "2",
               "--rpm", "1000", "--rate-file", "none", "--backoff-base", "0.05", "--backoff-max", "0.1",
               "--retry-window", "3", "--output", str(self.out), *extra]
        env = dict(os.environ, PYTHONPATH="src", AVABENCH_API_KEY="test")
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)

    def assert_consistent(self, expected_rows):
        rows = read_rows(self.out / "structural_l4_cases.csv")
        traces = read_jsonl(self.out / "structural_l4_trajectories.jsonl")
        row_keys = [(r["case_id"], r["condition_id"]) for r in rows]
        trace_keys = [(t["case_id"], t["condition_id"]) for t in traces]
        self.assertEqual(len(rows), expected_rows)
        self.assertEqual(len(set(row_keys)), len(row_keys), "duplicate rows")
        self.assertEqual(sorted(row_keys), sorted(trace_keys), "rows and trajectories differ")
        for row in rows:
            self.assertNotEqual(row["termination_reason"], "infrastructure_error")
        return rows

    def test_failures_stay_out_of_records(self):
        # job-specific faults: 503 and 429 are retried inside the turn; 400 fails the
        # interaction once, which is then rerun from scratch.
        def script(user, n):
            if user.endswith("sub-operations-no-last") and "-00:" in user and n == 1:
                return error(503)
            if user.endswith("sub-operations-first-two") and "-00:" in user and n == 1:
                return error(429, headers={"Retry-After": "1"})
            if user.endswith("sub-operations-no-last") and "-01:" in user and n == 1:
                return error(400, "context too long")
            return None

        with FakeAPI(script) as api:  # window above Retry-After (1 s) + rate-limit jitter (<= 5 s)
            result = self.run_cli(api.url, "--retry-window", "30")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.assert_consistent(4)
        failed = read_jsonl(self.out / "structural_l4_failed_attempts.jsonl")
        self.assertEqual([(f["kind"], f["condition_id"]) for f in failed], [(REQUEST_INVALID, "sub-operations-no-last")])
        by_key = {(r["case_id"][-2:], r["condition_id"]): r for r in rows}
        self.assertEqual(by_key[("01", "sub-operations-no-last")]["attempt"], "2")
        self.assertEqual(by_key[("00", "sub-operations-no-last")]["request_retries"], "1")
        self.assertEqual(by_key[("00", "sub-operations-first-two")]["request_retries"], "1")
        self.assertEqual(by_key[("00", "sub-operations-first-two")]["prompt_cached_tokens"], "64")
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        self.assertEqual((report["status"], report["completed_total"], report["expected"]), ("complete", 4, 4))
        retries = read_jsonl(self.out / "request_retries.jsonl")
        self.assertEqual(sorted(r["kind"] for r in retries), [RATE_LIMITED, REQUEST_INVALID, TRANSIENT])

    def test_fatal_error_pauses_and_resume_completes(self):
        with FakeAPI(lambda user, n: error(403, "model_not_available")) as api:
            result = self.run_cli(api.url)
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assert_consistent(0)
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        self.assertEqual(report["status"], "paused")
        self.assertIn("fatal", report["pause_reason"])
        self.assertIn("--resume", report["resume_command"])
        with FakeAPI() as api:
            result = self.run_cli(api.url, "--resume")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.assert_consistent(4)
        failed = Counter((f["case_id"], f["condition_id"]) for f in read_jsonl(self.out / "structural_l4_failed_attempts.jsonl"))
        self.assertTrue(failed)
        for row in rows:
            self.assertEqual(int(row["attempt"]), failed[(row["case_id"], row["condition_id"])] + 1)

    def test_outage_pauses_after_retry_window(self):
        with FakeAPI(lambda user, n: error(503)) as api:
            result = self.run_cli(api.url, "--retry-window", "0.5")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assert_consistent(0)
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        self.assertIn("retry window", report["pause_reason"])

    def test_repeated_interaction_failures_pause(self):
        with FakeAPI(lambda user, n: error(400, "bad request")) as api:
            result = self.run_cli(api.url, "--pause-consecutive-failures", "3")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assert_consistent(0)
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        self.assertIn("consecutive", report["pause_reason"])

    def test_unresolved_after_attempts(self):
        def script(user, n):
            return error(400, "always") if user.endswith("sub-operations-no-last") and "-00:" in user else None

        with FakeAPI(script) as api:
            result = self.run_cli(api.url)
        self.assertEqual(result.returncode, 4, result.stdout + result.stderr)
        self.assert_consistent(3)
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(len(report["unresolved"]), 1)

    def test_resume_repairs_records(self):
        with FakeAPI() as api:  # one endpoint: the protocol records its host and port
            self.assertEqual(self.run_cli(api.url).returncode, 0)
            cases = self.out / "structural_l4_cases.csv"
            traces = self.out / "structural_l4_trajectories.jsonl"
            lines = traces.read_text().splitlines()
            dropped = json.loads(lines[0])
            orphan = dict(json.loads(lines[1]), case_id="l4-not-a-recorded-case")
            traces.write_text("\n".join(lines[1:] + [json.dumps(orphan)]) + "\n")
            with cases.open("a") as stream:
                stream.write("structural_l4,l4,glm-5.3,partial")  # interrupted write, no newline
            result = self.run_cli(api.url, "--resume")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.assert_consistent(4)
        self.assertIn((dropped["case_id"], dropped["condition_id"]),
                      [(r["case_id"], r["condition_id"]) for r in rows])
        report = json.loads((self.out / "structural_l4_run_report.json").read_text())
        repair = report["repair"]
        self.assertTrue(repair["partial_csv_line"])
        self.assertEqual((repair["rows_without_trajectory"], repair["orphan_trajectories"]), (1, 1))
        self.assertEqual(report["completed_this_session"], 1)
        self.assertTrue(Path(repair["backup"]).exists())
        self.assertEqual(len(read_jsonl(self.out / "structural_l4_trajectories.orphaned.jsonl")), 1)
        self.assertEqual(len(read_rows(self.out / "structural_l4_cases.quarantined.csv")), 1)

    def test_resume_rejects_protocol_change(self):
        with FakeAPI() as api:
            self.assertEqual(self.run_cli(api.url).returncode, 0)
            before = (self.out / "structural_l4_cases.csv").read_text()
            result = self.run_cli(api.url, "--resume", variants="sub-operations-no-last")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Protocol differs", result.stderr)
        self.assertEqual((self.out / "structural_l4_cases.csv").read_text(), before)

    def test_dispatch_panel_then_resume_full_inventory(self):
        data = Path(self.tmp.name) / "data"
        family = data / "structural_l4"
        family.mkdir(parents=True)
        source = ROOT / "data" / family.name
        (family / "registry.json").write_bytes((source / "registry.json").read_bytes())
        tasks = json.loads((source / "queries.json").read_text())[:2]
        (family / "queries.json").write_text(json.dumps(tasks))
        panel = data / "panel.json"
        panel.write_text(json.dumps([tasks[1]["id"]]))
        report = self.out / "structural_l4_run_report.json"
        protocol = self.out / "structural_l4_protocol.json"
        with FakeAPI() as api:
            r = self.run_cli(api.url, "--data", str(data), "--dispatch-tasks", str(panel), limit=None)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            first = self.assert_consistent(2)
            self.assertEqual({r["case_id"] for r in first}, {tasks[1]["id"]})
            before = protocol.read_text()
            stats = json.loads(report.read_text())
            self.assertEqual((stats["status"], stats["pending"], stats["expected"]), ("batch_complete", 2, 4))
            r = self.run_cli(api.url, "--data", str(data), "--resume", limit=None)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(first, self.assert_consistent(4)[:2])
        self.assertEqual(protocol.read_text(), before)
        stats = json.loads(report.read_text())
        self.assertEqual((stats["status"], stats["completed_this_session"]), ("complete", 2))

    def test_stream_and_cap_enter_protocol(self):
        with FakeAPI() as api:
            result = self.run_cli(api.url, "--stream", "--max-tokens", "49152")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_consistent(4)
        protocol = json.loads((self.out / "structural_l4_protocol.json").read_text())["protocol"]
        self.assertEqual((protocol["transport"], protocol["max_tokens"]), ("stream", 49152))

    def test_supervisor_resumes_after_platform_pause(self):
        state = {"n": 0}
        lock = threading.Lock()

        def script(user, n):  # the first six requests fail: five in a row pause the run
            with lock:
                state["n"] += 1
                return error(400, "temporary") if state["n"] <= 6 else None

        with FakeAPI(script) as api:
            cmd = [sys.executable, "-B", "-m", "environments.supervise", "--model", MODEL, "--output", str(self.out),
                   "--families", "structural_l4", "--base-url", api.url, "--limit", "2", "--workers", "1",
                   "--resume-wait", "1", "--rate-file", "none"]
            env = dict(os.environ, PYTHONPATH="src", AVABENCH_API_KEY="test")
            result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_consistent(16)
        status = json.loads((self.out / "supervisor_status.json").read_text())
        self.assertEqual(status["state"], "complete")
        self.assertEqual([h["exit"] for h in status["history"]], [3, 0])
        self.assertIn("consecutive", status["history"][0]["reason"])

    def test_existing_records_need_resume(self):
        with FakeAPI() as api:
            self.assertEqual(self.run_cli(api.url).returncode, 0)
            result = self.run_cli(api.url)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)


if __name__ == "__main__":
    unittest.main()


class VLLMDriverTests(unittest.TestCase):
    def test_request_body_and_clone(self):
        from envtoolbench.v2.vllm_local import VLLMChatDriver

        policy = fast_policy()
        resilience = Resilience(policy=policy, gate=RateGate(policy.rpm, window_s=policy.window_s),
                                monitor=HealthMonitor(policy))
        base = VLLMChatDriver(model="qwen3.5-27b", endpoint="http://127.0.0.1:1/v1/chat/completions",
                              api_key="EMPTY", thinking_mode="enabled", max_tokens=49152,
                              resilience=resilience, stream=True, top_p=0.95, top_k=20)
        clone = base.with_user_id("avabench:structural_l4:case:cond")
        self.assertIsInstance(clone, VLLMChatDriver)
        self.assertIsNot(clone.stats, base.stats)
        self.assertIs(clone.resilience, base.resilience)
        body = clone.request_body(messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                                  tools=(), config=HarnessConfig(temperature=0.7))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"], body["max_tokens"]), (0.7, 0.95, 20, 49152))
        self.assertNotIn("user_id", body)
        self.assertNotIn("thinking", body)
        self.assertEqual(body["stream_options"], {"include_usage": True})

    def test_deepinfer_clone_keeps_settings(self):
        driver, _ = make_driver("http://127.0.0.1:1", fast_policy(), stream=True)
        clone = driver.with_user_id("other")
        self.assertIsInstance(clone, DeepInferChatDriver)
        self.assertEqual((clone.user_id, clone.stream, clone.model), ("other", True, driver.model))
        self.assertIsNot(clone.stats, driver.stats)
