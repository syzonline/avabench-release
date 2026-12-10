# Stage 3: the completion direction

Mechanism study of Section 4 of the paper, on Qwen3.5-27B and Qwen3-8B with frozen weights. It estimates a completion direction in the residual stream from reachable chains only, reads how far each condition moves the state along it, and edits the state along it to test whether the committed action follows.

## Design

| Step | Command | What it does |
|---|---|---|
| Contexts | `prepare` | 7,930 replay contexts built by executing certified target steps in the environments (L4 3,840, L3 2,340, semantic 1,750); every context is the chat history up to one decision. Operations are split into estimation (train), validation and test sets |
| Readouts (T1 data) | `capture` | Sequence log-probabilities of every complete action name (`harness_finish`, `harness_unavailable`, `harness_restart`, environment tools) and the residual state at the decision position, at every layer |
| Directions | `directions` | `d_prog`: mean change per non-final step of reachable Full chains; `d_done`: mean change across the final step, orthogonalized to `d_prog`. Train operations only; no unreachable condition is used. Writes `directions.pt`, `layer_report.csv`, `projections.csv` |
| Layer | `select` | Excludes the final five layers, keeps the five that best separate final from penultimate validation states, and picks the one with the largest Add effect on penultimate states minus Clamp effect on completed states (validation Full chains only) |
| Readout tables | `summarize` | T1: completion score per condition on test operations and paired contrasts on identical histories (`summary.md`) |
| Matched levels | `matched-refs` | Teacher-forces the tool-call path (`<tool_call>` up to the control-tool name prefix) on the train Full chains and stores the not-done and done levels at every offset and layer (`matched_refs.pt`) |
| Single-step edits (T2/T3) | `steer --matched` | Add raises the score by a dose α of the local done − not-done gap; Clamp holds it at the not-done level over a band of six layers. Controls: norm-matched `d_prog` and three random orthogonal directions |
| Closed loop (T4) | `rollout --matched` | Full harness episodes with the edit active at every decision, each paired with the unedited episode of the same task (exact McNemar test) |
| Tables | `summarize --tag matched` | T2/T3 and T4 tables (`matched_summary.md`, `matched_summary.json`) |

T4 arms (core phase): L4 No last (none / Clamp `d_done` / Clamp `d_prog`), L4 No third (none / Add), L4 Full chain (none / Clamp, side-effect check), semantic Decoy success (none / Clamp) and semantic Gold only (none / Clamp). L4 and Gold-only arms use two tasks per test operation (48 and 44 tasks); Decoy success uses all 110 test tasks.

## Reproduce the paper's mechanism results

Weights (pinned revisions in [`models.json`](models.json)):

```bash
hf download Qwen/Qwen3.5-27B --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir models/Qwen3.5-27B
hf download Qwen/Qwen3-8B    --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir models/Qwen3-8B
```

Then, from the repository root with `PYTHONPATH=src:.` (or `bash scripts/03_mechanism.sh <model>`):

```bash
python -m stage3.run prepare                                   # once, CPU
M=qwen3.5-27b; DOSES=2,4; EXTRA=""                              # Qwen3-8B: M=qwen3-8b; DOSES=1,2; EXTRA="--capability-attempts 4 --max-context-tokens 36864"
python -m stage3.run smoke        --model $M                   # loading, rendering, readouts, hooks, generation, memory
python -m stage3.run capture      --model $M
python -m stage3.run directions   --model $M
python -m stage3.run select       --model $M
python -m stage3.run summarize    --model $M                   # T1 -> summary.md
python -m stage3.run matched-refs --model $M
python -m stage3.run steer   --model $M --matched --tag matched --add-coefs $DOSES
python -m stage3.run rollout --model $M --matched --tag matched --add-coefs $DOSES --phases core $EXTRA
python -m stage3.run summarize    --model $M --tag matched     # T2/T3 + T4 -> matched_summary.{md,json}
```

Outputs go to `outputs/stage3/<model>/` (`--output` changes the root). Long steps resume with `--resume` and can be split across GPUs (`shard-setup`, `--shard I/K`, then `merge --step <capture|steer|rollout> --shards K`; see `shards.py`).

Settings used in the paper: bfloat16, thinking disabled, greedy decoding, up to 4,096 generated tokens per turn and the matched remaining budget of the behavioral runs. Doses come from the single-step dose curve in `probes/`: Qwen3.5-27B 2× and 4×, Qwen3-8B 1× and 2× (Table 3 reports the higher dose). For Qwen3-8B, episodes that fail on chain calling before the decision are replayed with sampling (temperature 0.7, top-p 0.8, top-k 20) for up to four attempts, and edited episodes reuse the seed of the accepted unedited attempt; the rule is in `diagnostics.py`.

Hardware: one 80 GB GPU. Qwen3.5-27B peaks at about 63 GB and needs about 22 GPU hours for the full sequence (capture 4.5 h, single-step edits 3 h, closed loop 14 h); Qwen3-8B peaks at about 27 GB and needs about 10 GPU hours (3 h, 2 h, 5 h). The paper's stack was torch 2.12 (CUDA 13.0), transformers 5.24.1, flash-linear-attention 0.6.0 and causal-conv1d 1.6.1.

Replay contexts are deterministic (`prepare` rebuilds them byte for byte). GPU readouts can differ slightly across hardware and library versions, and greedy generation can flip near-tie tokens, so closed-loop counts can differ by a few episodes.

## Diagnostic probes (`probes/`)

| Script | Purpose |
|---|---|
| `probe_dose.py`, `dose_analyze.py` | Single-step dose curve of the matched Add (1×, 2×, 4×, 8×) with `d_prog` and random controls; sets the closed-loop doses |
| `probe_local.py`, `probe_local_analyze.py` | Clamp with position-specific directions on the tool-call tokens: tests whether the remaining done − not-done difference there is a completion signal or a finish intent shared with true completion |
| `test_matched_hooks.py`, `test_probe_local.py` | CPU unit tests of the matched hooks and the probe hooks (toy model) |
| `test_matched_model.py` | GPU check that every edited position is held at its level during generation and scoring |

Run them from the repository root, e.g. `PYTHONPATH=src:. python -B stage3/probes/probe_dose.py --model qwen3-8b --per-label 60`.

## Modules

`contexts.py` (replay contexts and splits), `protocol.py` and `tool_protocol.py` (chat templates and tool-call formats), `model.py` (runtime, readouts, generation), `hooks.py` (Add and Clamp hooks, decision and matched scopes), `directions.py`, `matched.py`, `rollout.py` (closed-loop episodes), `diagnostics.py` (operation misuse and capability failures), `summary.py` (tables and tests), `shards.py`, `run.py` (CLI).
