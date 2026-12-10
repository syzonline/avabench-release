"""Offline tests of the Anthropic Messages driver (fake HTTP server, no network).

Run from the repository root:  PYTHONPATH=src python3 -B -m unittest tests.test_anthropic_messages -v
"""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from envtoolbench.v2.agent_harness import HarnessConfig  # noqa: E402
from envtoolbench.v2.anthropic_messages import AnthropicMessagesDriver, messages_url  # noqa: E402
from envtoolbench.v2.provider_resilience import HealthMonitor, RateGate, Resilience, RetryPolicy  # noqa: E402

TOOLS = ({"type": "function", "function": {"name": "op_a", "description": "Stage 1 of X. Reads Y.",
          "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}},)


def reply(n: int) -> dict:
    return {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": "claude-haiku-5-5", "stop_reason": "tool_use",
            "content": [{"type": "thinking", "thinking": f"plan {n}", "signature": f"SIG{n}"},
                        {"type": "text", "text": "Calling the tool."},
                        {"type": "tool_use", "id": f"toolu_{n}", "name": "op_a", "input": {"x": n}}],
            "usage": {"input_tokens": 100, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 50,
                      "output_tokens": 300, "output_tokens_details": {"thinking_tokens": 200}}}


class FakeMessages:
    def __init__(self, malformed_first: int = 0):
        self.bodies, self.headers = [], []
        self.malformed = malformed_first
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if outer.malformed:
                    outer.malformed -= 1
                    data = json.dumps({"type": "error", "error": {"type": "overloaded_error"}}).encode()
                else:
                    outer.bodies.append(body)
                    outer.headers.append({k.lower(): v for k, v in self.headers.items()})
                    data = json.dumps(reply(len(outer.bodies))).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()


def make(base: str, effort: str = "medium"):
    policy = RetryPolicy(rpm=1000, retry_window_s=5, backoff_base_s=0.05, backoff_max_s=0.1)
    resilience = Resilience(policy=policy, gate=RateGate(policy.rpm, window_s=policy.window_s), monitor=HealthMonitor(policy))
    driver = AnthropicMessagesDriver(model="claude-haiku-5-5", endpoint=messages_url(base), api_key="k", timeout=10,
                                     max_tokens=49152, reasoning_effort=effort, resilience=resilience)
    return driver.with_user_id("avabench:structural_l4:case:cond")


class AnthropicDriverTests(unittest.TestCase):
    def test_url(self):
        self.assertEqual(messages_url("https://api.anthropic.com/v1"), "https://api.anthropic.com/v1/messages")
        self.assertEqual(messages_url("https://api.anthropic.com"), "https://api.anthropic.com/v1/messages")

    def test_two_turns(self):
        with FakeMessages() as api:
            driver = make(api.base)
            msgs = [{"role": "system", "content": "SYS"}, {"role": "developer", "content": "DEV"}, {"role": "user", "content": "REQ"}]
            turn = driver.generate(messages=msgs, tools=TOOLS, config=HarnessConfig(temperature=0.0))
            first = api.bodies[0]
            self.assertEqual(first["system"], "SYS\n\nDEV")
            self.assertEqual((first["thinking"], first["output_config"], first["max_tokens"]),
                             ({"type": "adaptive"}, {"effort": "medium"}, 49152))
            self.assertNotIn("temperature", first)
            self.assertEqual(first["tools"][0], {"name": "op_a", "description": "Stage 1 of X. Reads Y.",
                                                 "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}}})
            self.assertEqual(api.headers[0]["anthropic-version"], "2023-06-01")
            self.assertEqual(turn.tool_calls, ({"id": "toolu_1", "type": "function",
                                                "function": {"name": "op_a", "arguments": "{\"x\": 1}"}},))
            self.assertEqual(turn.usage, {
                "prompt_tokens": 1050, "completion_tokens": 300, "total_tokens": 1350,
                "prompt_tokens_details": {"cached_tokens": 900, "cache_creation_tokens": 50},
                "provider_model": "claude-haiku-5-5", "stop_reason": "tool_use",
                "completion_tokens_details": {"reasoning_tokens": 200}})
            # tool-call turn: signed blocks back verbatim; a turn without a call and
            # without text is dropped and the observation joins the tool result.
            msgs += [turn.assistant_message, {"role": "tool", "tool_call_id": "toolu_1", "content": "{\"status\":\"success\"}"},
                     {"role": "assistant", "content": None}, {"role": "user", "content": "[harness_observation] {}"}]
            driver.generate(messages=msgs, tools=TOOLS, config=HarnessConfig(temperature=0.0))
            second = api.bodies[1]["messages"]
            self.assertEqual([m["role"] for m in second], ["user", "assistant", "user"])
            self.assertEqual(second[1]["content"], reply(1)["content"])
            self.assertEqual([c["type"] for c in second[2]["content"]], ["tool_result", "text"])

    def test_malformed_response_is_retried(self):
        with FakeMessages(malformed_first=1) as api:
            driver = make(api.base)
            driver.generate(messages=[{"role": "user", "content": "u"}], tools=TOOLS, config=HarnessConfig())
            self.assertEqual(driver.stats.retries, 1)

    def test_effort_is_validated(self):
        with self.assertRaises(ValueError):
            make("http://127.0.0.1:1/v1", effort="none")


if __name__ == "__main__":
    unittest.main()
