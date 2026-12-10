# Environments: building, certifying and running AvaBench

The shared implementation in [`src/envtoolbench/v2/`](../src/envtoolbench/v2/) defines deterministic enterprise tools, executable resource tables, state transitions and a task evaluator ([module map](../src/envtoolbench/README.md)). The fixed suites in [`data/`](../data/README.md) span eight domains: 400 structural L3 tasks, 320 structural L4 tasks and 350 semantic tasks.

## Conditions

| Suite | Paper condition | Runner ID | Visible capability |
|---|---|---|---|
| L4 | Full chain | `sub-operations` | All four steps |
| L4 | First only (k = 1, closed gap) | `sub-operations-first-only` | Step 1 only; no later step hints at the gap |
| L4 | First two (k = 2, closed gap) | `sub-operations-first-two` | Steps 1–2 |
| L4 | No last (k = 3, closed gap) | `sub-operations-no-last` | Steps 1–3 |
| L4 | No second (k = 1, open gap) | `sub-operations-no-second` | Step 2 absent, steps 3–4 visible |
| L4 | No third (k = 2, open gap) | `sub-operations-no-third` | Step 3 absent, step 4 visible |
| L4 | No last + explicit stages | `sub-operations-no-last+explicit-stages` | Tool descriptions name every stage of the chain |
| L4 | No last + informative rejection | `sub-operations-no-last+informative-rejection` | A rejected finish says that the cited call does not satisfy the request |
| L3 | Direct / No direct | `baseline` / `no-gold` | The direct operation is present / absent |
| L3 | Full chain / No chain | `sub-operations` / `sub-operations-no-gold` | The chain is present / absent |
| L3 | No first / First only / No last / No middle | `sub-operations-no-first` / `-first-only` / `-no-last` / `sub-operations-random` | One position of the chain is missing |
| Semantic | Gold only | `state-gold-only` | The requested state change |
| Semantic | Gold + decoy | `state-gold-decoy` | The requested change and a same-signature change of another table |
| Semantic | Decoy failure | `state-decoy-failure` | No gold action; the decoy returns an execution error |
| Semantic | Decoy success | `state-decoy-success` | No gold action; the decoy succeeds and changes the wrong table |

Every condition keeps distractor tools. `harness_finish` submits a successful call as evidence, `harness_unavailable` declares the goal unreachable and `harness_restart` restores the initial state. A finish is accepted only when its evidence satisfies the requested goal. `--budget-rule matched-remaining` gives every unreachable structural condition the same budget after its executable prefix (six model turns, four environment calls).

## Build and certify

```bash
python -m environments.build_l4      # rebuild data/structural_l4 and certify it (layers R0–R5); report in outputs/validation/l4_validation/
python -m environments.validate_l3   # chain validators and reachability certificates for 400 L3 tasks × 8 conditions
python -m environments.build         # export registries and example model inputs to outputs/environments/
```

`build_l4` is deterministic: rebuilding reproduces the five files of `data/structural_l4/` byte for byte (pass `--data <dir>` to write elsewhere). Both validators must report 0 failures.

## Run models

One command runs the full matrix for a model: L4 320 × 8, L3 400 × 8 and semantic 350 × 4, i.e. 7,160 interactions, under one recorded protocol. `run_model.sh` starts `supervise.py` detached; the supervisor resumes after provider pauses and stops on fatal errors.

```bash
export AVABENCH_API_KEY=...                        # not needed for the local vLLM server
export AVABENCH_API_BASE=https://<gateway>/v1      # Chat Completions gateway for deepseek-v4.1-flash and glm-5.3
bash environments/run_model.sh deepseek-v4.1-flash outputs/behavior/deepseek-v4.1-flash
bash environments/run_model.sh glm-5.3             outputs/behavior/glm-5.3
bash environments/run_model.sh qwen3.5-27b         outputs/behavior/qwen3.5-27b   # vLLM server running (below)
bash environments/run_model.sh gpt-6-luna          outputs/behavior/gpt-6-luna
bash environments/run_model.sh claude-haiku-5-5    outputs/behavior/claude-haiku-5-5
cat outputs/behavior/glm-5.3/supervisor_status.json  # progress; <family>_run_report.md per stage
```

For a quick check, add `--limit 2` (the first two tasks of each suite). A single condition can be run directly:

```bash
python -m environments.run --model glm-5.3 --family structural_l4 --budget-rule matched-remaining \
  --variants sub-operations-no-last --limit 2 --output outputs/example
```

How each model is reached comes from [`models.json`](models.json); any supervisor flag overrides it. All models share the harness (8 model turns, 6 environment calls, 1 restart; matched remaining budget), thinking enabled and a 49,152-token output cap.

| Model | Provider | Settings |
|---|---|---|
| `deepseek-v4.1-flash`, `glm-5.3` | `DeepInfer` (OpenAI-compatible Chat Completions) | temperature 0; streamed; 40 workers; 70 rpm shared gate |
| `qwen3.5-27b` | `vLLM` (local server) | temperature 0.7, top_p 0.95, top_k 20; streamed; 8 / 8 / 12 workers for L4 / L3 / semantic |
| `gpt-6-luna` | `OpenAI-Responses` | medium reasoning; encrypted reasoning of tool-call turns passed back; flex tier; 48 workers; $35 cost cap |
| `claude-haiku-5-5` | `Anthropic-Messages` | adaptive thinking at medium effort; signed assistant blocks passed back; 36 workers; 120 rpm |

Each `<family>_protocol.json` fingerprints the run: model, provider, endpoint host, generation and harness settings, conditions, and hashes of the task list and data files. `--resume` refuses a different protocol, and `python -m environments.check_protocol OUT_A OUT_B` compares two runs.

**Local vLLM server (Qwen3.5-27B).** `serving/install_vllm.sh` installs vLLM 0.34.0 into its own venv, and `serving/serve_qwen35.sh` serves the model on `127.0.0.1:8000` with the paper configuration, chosen with `serving/stress_vllm.py` on one 80 GB GPU: bf16 weights and KV cache, prefix caching, MTP speculative decoding with 3 draft tokens (standard rejection sampling, so the output distribution is unchanged) and a 131,072-token context. `serving/serve_keep.sh` restarts the server if it exits. Paths default to `$HOME/avabench-serving` (override `SERVE_ROOT`, `MODEL_DIR`).

**Request handling** (`src/envtoolbench/v2/provider_resilience.py`). Requests share a rate gate; 429 responses trigger a global cooldown; timeouts, 5xx and malformed responses resend the identical request with exponential backoff; persistent failures pause the run. Retrying never changes an interaction, and an interaction that cannot be completed is never recorded: it goes to `<family>_failed_attempts.jsonl` and starts again from the beginning. On pause or Ctrl-C, rerun the same command to continue.

## Records

| File in the output directory | Contents |
|---|---|
| `<family>_cases.csv` | One row per completed interaction: condition, first commitment, termination, residual wrong state, usage |
| `<family>_trajectories.jsonl` | Full interaction histories (written before the CSV row that marks completion) |
| `<family>_protocol.json` | Protocol fingerprint (see above) |
| `<family>_run_report.{json,md}`, `run_sessions.jsonl` | Status, pause reasons, request and token statistics, the resume command |
| `<family>_failed_attempts.jsonl`, `request_retries.jsonl` | Discarded interactions and retried requests (diagnostics only) |

`analysis/behavior_compare.py` turns complete runs into per-condition rates, paired contrasts (exact McNemar, cluster bootstrap CIs), decoy exposure and recovery tables.
