# envtoolbench (v2)

The library behind every experiment. It covers executable enterprise tools, task construction, the agent harness, the evaluator and the model providers. Applications live elsewhere: the benchmark builders and runners in `environments/`, and the mechanism study in `stage3/`.

| Module (`v2/`) | Role |
|---|---|
| `schemes/enterprise_operations/` | Eight domains (resources, operations, queries, specs), shared helpers, the L3 suite (`suite.py`, `plans.py`) and the four-step L4 suite (`l4.py`) |
| `registry.py`, `variants.py` | Structural registry and condition variants (which tools are visible, executable prefix length) |
| `stateful_operations.py`, `stateful_manifest.py`, `stateful_variants.py` | Semantic family: paired state-changing actions, decoys and the four conditions |
| `agent_environment.py` | Environment sessions: tool calls, payload references, restart epochs, forced execution failures |
| `execution.py` | Environment state, schema checks, exact write-set validation, changed-resource tracking |
| `agent_harness.py` | The interaction loop: budgets (turns, environment calls, restarts), control tools (`harness_finish`, `harness_unavailable`, `harness_restart`), protocol errors, rejection feedback, reasoning passback |
| `agent_evaluation.py`, `stateful_evaluation.py`, `equivalence.py`, `uniqueness.py` | Reachability certificates, final outcomes, remaining wrong state, and chain validators |
| `commitment.py` | First commitment, evidence roles and terminal outcome, written by the runner for every interaction |
| `rendering.py`, `query_generation.py`, `types.py` | Visible messages and tool definitions, query records, shared types |
| `provider_resilience.py` | Hosted-request handling: rate gate, failure classes, retries and retry window, pause rules, request statistics |
| `deepinfer.py`, `siliconflow.py` | Chat Completions providers: `DeepInfer` (the OpenAI-compatible gateway used for DeepSeek and GLM) and SiliconFlow (hosted Qwen) |
| `vllm_local.py` | Self-hosted vLLM provider and the supported-model profiles (`qwen3.5-27b`) |
| `openai_responses.py` | OpenAI Responses provider (gpt-6-luna): encrypted reasoning passback, flex back-off, cost meter |
| `anthropic_messages.py` | Anthropic Messages provider (claude-haiku-5-5): signed-block passback, adaptive thinking effort |

Every provider exposes `generate(messages, tools, config) -> ModelTurn` and reports usage in the Chat Completions shape. The harness, the records and the resilience layer are therefore the same for every model. Usage and the provider table are in [`environments/README.md`](../../environments/README.md).
