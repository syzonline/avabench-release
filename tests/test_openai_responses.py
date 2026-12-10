"""Offline tests of the OpenAI Responses driver (fake HTTP server, no network).

Run from the repository root:  PYTHONPATH=src python3 -B -m unittest tests.test_openai_responses -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envtoolbench.v2.agent_harness import HarnessConfig  # noqa: E402
from envtoolbench.v2.openai_responses import (  # noqa: E402
    CostMeter,
    OpenAIResponsesDriver,
    chat_messages_to_input,
    request_cost,
)
from envtoolbench.v2.provider_resilience import (  # noqa: E402
    HealthMonitor,
    RateGate,
    Resilience,
    RetryPolicy,
    RunPaused,
)

TOOL = {"type": "function", "function": {"name": "lookup", "description": "Look up.",
        "parameters": {"type": "object", "properties": {"sku": {"type": "string"}}}}}


def payload(n: int) -> dict:
    return {
        "id": f"resp_{n}", "status": "completed", "service_tier": "flex",
        "output": [
            {"type": "reasoning", "id": f"rs_{n}", "summary": [], "encrypted_content": f"ENC{n}", "status": None},
            {"type": "function_call", "id": f"fc_{n}", "call_id": f"call_{n}", "name": "lookup",
             "arguments": "{\"sku\": \"A\"}", "status": "completed"},
        ],
        "usage": {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600},
                  "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 150}, "total_tokens": 1200},
    }


class FakeResponses:
    def __init__(self, fail_first=None):
        self.bodies = []
        self.fail_first = list(fail_first or [])
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if outer.fail_first:
                    status, message = outer.fail_first.pop(0)
                    data = json.dumps({"error": {"code": message, "message": message}}).encode()
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "300")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                outer.bodies.append(body)
                data = json.dumps(payload(len(outer.bodies))).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1/responses"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


def make(url, meter=None, effort="medium"):
    policy = RetryPolicy(rpm=1000, retry_window_s=5, backoff_base_s=0.05, backoff_max_s=0.1)
    resilience = Resilience(policy=policy, gate=RateGate(policy.rpm, window_s=policy.window_s), monitor=HealthMonitor(policy))
    driver = OpenAIResponsesDriver(model="gpt-6-luna", endpoint=url, api_key="test", reasoning_effort=effort,
                                   resilience=resilience, cost_meter=meter)
    return driver.with_user_id("avabench:structural_l4:case:cond"), resilience


class ConversionTests(unittest.TestCase):
    def test_messages_to_items(self):
        messages = [
            {"role": "system", "content": "s1"}, {"role": "system", "content": "s2"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1"}],
             "responses_items": payload(1)["output"]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"status\":\"success\"}"},
            {"role": "assistant", "content": "plain text, no call"},
            {"role": "user", "content": "[harness_observation] ..."},
        ]
        items = chat_messages_to_input(messages)
        self.assertEqual(items[0], {"role": "system", "content": "s1\n\ns2"})
        self.assertEqual(items[2], {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC1"})
        self.assertEqual(items[3]["type"], "function_call")
        self.assertNotIn("status", items[3])
        self.assertEqual(items[4], {"type": "function_call_output", "call_id": "call_1", "output": "{\"status\":\"success\"}"})
        self.assertEqual(items[5], {"role": "assistant", "content": "plain text, no call"})

    def test_cost(self):
        usage = payload(1)["usage"]
        standard = (400 * 0.125 + 600 * 0.01 + 200 * 0.50) / 1e6
        self.assertAlmostEqual(request_cost("gpt-6-luna", usage, "default"), standard)
        self.assertAlmostEqual(request_cost("gpt-6-luna", usage, "flex"), standard / 2)


class DriverTests(unittest.TestCase):
    def test_two_turns_pass_reasoning_back(self):
        with FakeResponses() as api, tempfile.TemporaryDirectory() as tmp:
            meter = CostMeter(Path(tmp) / "cost.json", cap=10.0)
            driver, _ = make(api.url, meter)
            config = HarnessConfig(temperature=1.0)
            messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
            turn = driver.generate(messages=messages, tools=(TOOL,), config=config)
            self.assertEqual(turn.tool_calls[0]["id"], "call_1")
            self.assertEqual(turn.usage["prompt_tokens_details"]["cached_tokens"], 600)
            self.assertEqual(turn.usage["completion_tokens_details"]["reasoning_tokens"], 150)
            first = api.bodies[0]
            self.assertEqual((first["store"], first["include"], first["reasoning"]),
                             (False, ["reasoning.encrypted_content"], {"effort": "medium"}))
            self.assertNotIn("temperature", first)
            self.assertEqual(first["tools"][0]["name"], "lookup")
            self.assertEqual(first["prompt_cache_key"], "avabench:structural_l4:case:cond")
            messages += [turn.assistant_message, {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
            driver.generate(messages=messages, tools=(TOOL,), config=config)
            second = api.bodies[1]["input"]
            self.assertIn({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC1"}, second)
            self.assertEqual(second[-1], {"type": "function_call_output", "call_id": "call_1", "output": "ok"})
            state = meter.state()
            self.assertEqual((state["requests"], state["input"], state["cached"]), (2, 2000, 1200))

    def test_effort_none_sends_temperature(self):
        with FakeResponses() as api:
            driver, _ = make(api.url, effort="none")
            driver.generate(messages=[{"role": "user", "content": "u"}], tools=(TOOL,), config=HarnessConfig(temperature=0.0))
            self.assertEqual(api.bodies[0]["temperature"], 0.0)

    def test_cost_cap_pauses(self):
        with FakeResponses() as api, tempfile.TemporaryDirectory() as tmp:
            meter = CostMeter(Path(tmp) / "cost.json", cap=1e-9)
            driver, resilience = make(api.url, meter)
            driver.generate(messages=[{"role": "user", "content": "u"}], tools=(TOOL,), config=HarnessConfig())
            with self.assertRaises(RunPaused):
                driver.generate(messages=[{"role": "user", "content": "u"}], tools=(TOOL,), config=HarnessConfig())
            self.assertTrue(resilience.monitor.paused.is_set())
            self.assertIn("cost cap reached", resilience.monitor.reason)
            self.assertEqual(len(api.bodies), 1)


class FlexTests(unittest.TestCase):
    def test_flex_unavailable_backs_off_this_request_only(self):
        with FakeResponses(fail_first=[(429, "flex_unavailable")]) as api:
            driver, resilience = make(api.url)
            turn = driver.generate(messages=[{"role": "user", "content": "u"}], tools=(TOOL,), config=HarnessConfig())
            self.assertEqual(turn.tool_calls[0]["id"], "call_1")
            self.assertEqual((driver.stats.retries, driver.stats.rate_limited), (1, 0))
            self.assertLess(driver.stats.backoff_wait_s, 1.0)  # test policy: 0.05 s base, not Retry-After 300

    def test_real_rate_limit_is_still_rate_limited(self):
        import io
        import urllib.error
        from envtoolbench.v2.provider_resilience import RATE_LIMITED, classify_failure
        err = urllib.error.HTTPError("u", 429, "x", {"Retry-After": "1"}, io.BytesIO(b'{"error":{"code":"rate_limit_exceeded"}}'))
        self.assertEqual(classify_failure(err).kind, RATE_LIMITED)


if __name__ == "__main__":
    unittest.main()
