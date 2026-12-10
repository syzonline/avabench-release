# Tests

The tests run offline against local fake HTTP servers and use the standard library only. Run them from the repository root:

```bash
PYTHONPATH=src python -B -m unittest tests.test_resilience tests.test_openai_responses tests.test_anthropic_messages tests.test_run_setup
```

| Suite | Tests | Covers |
|---|---:|---|
| `test_resilience.py` | 25 | The Chat Completions and vLLM drivers on the hosted-request path: failure classification, the shared rate gate and its cooldown, retries and the retry window, pause rules, streamed responses. Also the runner: failures stay out of the records, pause and resume, record repair, protocol mismatch, and the supervisor auto-resume |
| `test_openai_responses.py` | 7 | The Responses provider: message and item conversion, encrypted reasoning passback over two turns, cost metering and the cost cap, a per-request back-off for `flex_unavailable` |
| `test_anthropic_messages.py` | 4 | The Messages provider: request body (system, tools, adaptive thinking, no temperature), signed-block passback, user-turn merging, usage mapping, retry of a malformed response |
| `test_run_setup.py` | 7 | One invocation per model reproduces the commands of the paper's five runs (`environments/models.json`); per-stage workers; flags override the model entry; the Qwen3.5-27B model profile |

The mechanism code is checked on the GPU host. `python -m stage3.run smoke --model <model>` covers loading, rendering, readouts, hooks, generation and memory, and `stage3/probes/test_*.py` checks the position-matched hooks (see [`../stage3/README.md`](../stage3/README.md)).
