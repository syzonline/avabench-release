"""Run setup: one invocation per model reproduces the commands of the paper's runs (public endpoints).

Run from the repository root:  PYTHONPATH=src python3 -B -m unittest tests.test_run_setup -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from environments import supervise  # noqa: E402
from envtoolbench.v2.provider_resilience import HealthMonitor, RateGate, Resilience, RetryPolicy  # noqa: E402
from envtoolbench.v2.vllm_local import VLLMChatDriver, get_vllm_profile  # noqa: E402

# DeepSeek and GLM take their Chat Completions gateway from AVABENCH_API_BASE.
GATEWAY = os.environ.setdefault("AVABENCH_API_BASE", "https://gateway.example/v1")

L4 = ("sub-operations,sub-operations-first-only,sub-operations-no-second,sub-operations-no-third,"
      "sub-operations-first-two,sub-operations-no-last,sub-operations-no-last+explicit-stages,"
      "sub-operations-no-last+informative-rejection")
QWEN_NOTE = ("vLLM 0.34.0 on 1xH800; Qwen3.5-27B local bf16 weights; bf16 KV; MTP 3 draft tokens "
             "(standard rejection sampling); prefix caching; max_model_len 131072")
COMMON = ["--family", "structural_l4", "--variants", L4, "--budget-rule", "matched-remaining", "--save-trajectories",
          "--max-tokens", "49152"]
# environments.run arguments logged by the supervisors of the full runs (structural_l4 stage), with public endpoints.
LOGGED = {
    "deepseek-v4.1-flash": ["--model", "deepseek-v4.1-flash", "--provider", "DeepInfer", "--base-url", GATEWAY,
                            *COMMON, "--timeout", "300", "--workers", "40", "--rpm", "70", "--retry-window", "3600",
                            "--output", "OUT", "--resume", "--stream", "--request-deadline", "10800"],
    "glm-5.3": ["--model", "glm-5.3", "--provider", "DeepInfer", "--base-url", GATEWAY,
                *COMMON, "--timeout", "300", "--workers", "40", "--rpm", "70", "--retry-window", "3600",
                "--output", "OUT", "--resume", "--stream", "--request-deadline", "10800"],
    "qwen3.5-27b": ["--model", "qwen3.5-27b", "--provider", "vLLM", "--base-url", "http://127.0.0.1:8000",
                    *COMMON, "--timeout", "600.0", "--workers", "8", "--rpm", "1000000.0", "--retry-window", "3600.0",
                    "--output", "OUT", "--resume", "--rate-file", "none", "--stream", "--request-deadline", "10800.0",
                    "--top-p", "0.95", "--top-k", "20", "--serving-note", QWEN_NOTE],
    "gpt-6-luna": ["--model", "gpt-6-luna", "--provider", "OpenAI-Responses", "--base-url", "https://api.openai.com",
                   *COMMON, "--timeout", "900.0", "--workers", "48", "--rpm", "280.0", "--retry-window", "3600.0",
                   "--output", "OUT", "--resume", "--rate-file", "none", "--reasoning-effort", "medium",
                   "--service-tier", "flex", "--cost-cap", "35.0", "--cost-file", "OUT/openai_cost.json"],
    "claude-haiku-5-5": ["--model", "claude-haiku-5-5", "--provider", "Anthropic-Messages",
                         "--base-url", "https://api.anthropic.com/v1", *COMMON, "--timeout", "300", "--workers", "36",
                         "--rpm", "120.0", "--retry-window", "3600", "--output", "OUT", "--resume",
                         "--rate-file", "OUT/rate.json", "--reasoning-effort", "medium"],
}


def normalize(tokens):
    out = []
    for token in tokens:
        try:
            out.append(float(token))
        except ValueError:
            out.append(token)
    return out


class CommandReproductionTests(unittest.TestCase):
    def test_one_invocation_per_model_reproduces_the_logged_command(self):
        for model, logged in LOGGED.items():
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                args = supervise.parse_args(["--model", model, "--output", tmp])
                cmd = supervise.Supervisor(args).command("structural_l4")[4:]  # after python -B -m environments.run
                cmd = [token.replace(tmp, "OUT") for token in cmd]
                self.assertEqual(normalize(cmd), normalize(logged))

    def test_qwen_stage_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup = supervise.Supervisor(supervise.parse_args(["--model", "qwen3.5-27b", "--output", tmp]))
            workers = {f: sup.command(f)[sup.command(f).index("--workers") + 1] for f in supervise.STAGES}
            self.assertEqual(workers, {"structural_l4": "8", "structural": "8", "semantic": "12"})

    def test_flags_override_the_model_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = supervise.parse_args(["--model", "glm-5.3", "--output", tmp, "--workers", "80", "--no-stream"])
            cmd = supervise.Supervisor(args).command("semantic")
            self.assertEqual(cmd[cmd.index("--workers") + 1], "80")
            self.assertNotIn("--stream", cmd)

    def test_local_server_needs_no_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(supervise.parse_args(["--model", "qwen3.5-27b", "--output", tmp]).api_key_default, "EMPTY")
            self.assertIsNone(supervise.parse_args(["--model", "glm-5.3", "--output", tmp]).api_key_default)

    def test_models_file_uses_known_keys(self):
        for model, entry in supervise.load_models().items():
            self.assertFalse(set(entry) - set(supervise.DEFAULTS) - {"api_key"}, model)


class VLLMProfileTests(unittest.TestCase):
    def resilience(self):
        policy = RetryPolicy()
        return Resilience(policy=policy, gate=RateGate(policy.rpm, window_s=policy.window_s), monitor=HealthMonitor(policy))

    def test_qwen_signature_defaults(self):
        profile = get_vllm_profile("qwen3.5-27b")
        self.assertEqual((profile.top_p, profile.top_k, profile.weights), (0.95, 20, "Qwen/Qwen3.5-27B"))
        driver = VLLMChatDriver(model="qwen3.5-27b", endpoint="http://127.0.0.1:1/v1/chat/completions", api_key="EMPTY",
                                thinking_mode="enabled", resilience=self.resilience())
        self.assertEqual((driver.top_p, driver.top_k), (0.95, 20))

    def test_unknown_model_is_rejected(self):
        with self.assertRaises(ValueError):
            VLLMChatDriver(model="some-other-model", endpoint="http://127.0.0.1:1", api_key="EMPTY",
                           thinking_mode="enabled", resilience=self.resilience())


if __name__ == "__main__":
    unittest.main()
