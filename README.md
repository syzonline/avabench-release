# When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models

**AvaBench**: code and data for the paper (anonymous ACL submission).

[Overview](#overview) · [Results](#results) · [Repository](#repository) · [Reproduce](#reproduce)

<p align="center"><img src="assets/fig1_conditions.png" width="620" alt="AvaBench conditions"></p>

## Overview

Can a tool-calling model tell when the available tools cannot complete a user's goal? AvaBench removes required steps from executable tool chains, or replaces the goal action with a same-signature decoy, and certifies for every task whether the goal stays reachable. It scores the model's **first commitment**: claim completion, declare the goal unavailable, or keep working.

- **AvaBench.** 1,070 executable tasks in eight enterprise domains: L3 and L4 tool chains broken at controlled positions, plus semantic decoys. Every task × condition carries a reachability label certified against the tool implementations, and the first-commitment protocol separates executed progress from gap visibility.
- **Partial affordance trap.** Across five model families, local progress and decoy success receipts lead models to claim completion early. With only the final step missing, roughly a third to over three-quarters of first commitments falsely claim completion. When the missing stage is exposed, these claims nearly disappear. Final accuracy hides the error because models often withdraw a rejected claim.
- **Completion direction.** A residual-stream direction estimated from reachable chains alone gates commitment in Qwen3.5-27B and Qwen3-8B. Adding it makes models claim completion even past a gap they can see. Clamping it to its not-done level reduces premature claims while genuine completion still goes through.

## Results

<p align="center"><img src="assets/fig2a_behavior.png" width="100%" alt="Behavioral results"></p>

**Behavior.** Final accuracy vs. first-commitment accuracy of the five models. Points from left to right: Direct, Full chain, First two and No last, with the dashed line separating reachable from unreachable. The shaded gap counts false completion claims that are corrected after rejection.

<p align="center"><img src="assets/fig3_readout.png" width="88%" alt="Completion-direction readout"></p>

**Readout.** (a) On identical histories, closed gaps move the state toward completion along the completion direction, open gaps keep it near the not-done level, and explicit stages pull it back. (b) The unedited probability of calling `harness_finish` follows the same pattern. (c–d) The shift appears in the upper half of the network.

<p align="center"><img src="assets/fig2b_interventions.png" width="88%" alt="Interventions along the completion direction"></p>

**Intervention.** Single-decision change in `harness_finish` (pp) on held-out contexts. Add induces false completion claims where models otherwise hold back; Clamp suppresses them under closed gaps. Equal-size controls along the progress direction and random directions have no comparable effect. Hatched bars are genuine semantic completion.

## Repository

| Path | Contents |
|---|---|
| [`src/envtoolbench/`](src/envtoolbench/README.md) | Environment library: tools, resources, harness, evaluator, model providers |
| [`data/`](data/README.md) | Fixed suites L3 / L4 / semantic with certificates and checksums |
| [`environments/`](environments/README.md) | Build and certify suites; run the behavioral matrix for every model; vLLM serving |
| [`stage3/`](stage3/README.md) | Mechanism study: replay contexts, directions, layer selection, Add/Clamp, closed-loop episodes, probes |
| `analysis/` | Behavioral statistics (`behavior_compare.py`) and paper figures/tables (`paper/`) |
| `scripts/` | One script per reproduction step |
| [`tests/`](tests/README.md) | Offline unit tests (43) |

## Reproduce

**Setup.** Python ≥ 3.10. The benchmark, validators and API runners need only the standard library.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # benchmark + runners
pip install -e '.[analysis]'      # statistics, figures, tables
pip install -e '.[mechanism]'     # Stage 3 (install torch for your CUDA first)
```

| Step | Command | Needs | Output |
|---|---|---|---|
| 1. Build & verify | `bash scripts/01_build_and_verify.sh` | CPU, ~5 min | `outputs/validation/` |
| 2. Behavior | `bash scripts/02_behavior.sh MODEL` | API key, or 1 GPU for Qwen | `outputs/behavior/MODEL/` |
| 3. Mechanism | `bash scripts/03_mechanism.sh qwen3.5-27b` / `qwen3-8b` | 1 × 80 GB GPU (~22 h / ~10 h) | `outputs/stage3/MODEL/` |
| 4. Paper outputs | `bash scripts/04_paper_outputs.sh` | CPU | `outputs/analysis/`, `outputs/paper/` |

**1. Build & verify.** Runs the unit tests and checks the suite checksums. It rebuilds L4 and certifies it (R0–R5); the rebuild reproduces `data/structural_l4/` byte for byte. It then certifies all 400 × 8 L3 task–condition pairs. Every check must pass.

**2. Behavioral runs.** One command per model runs the full matrix: L4 320 × 8, L3 400 × 8 and semantic 350 × 4, i.e. 7,160 interactions under one recorded protocol. It runs detached and resumes automatically after provider pauses. Add `--limit 2` for a smoke run.

| `MODEL` | API | Environment |
|---|---|---|
| `deepseek-v4.1-flash`, `glm-5.3` | OpenAI-compatible Chat Completions | `AVABENCH_API_BASE`, `AVABENCH_API_KEY` |
| `gpt-6-luna` | OpenAI Responses | `AVABENCH_API_KEY` |
| `claude-haiku-5-5` | Anthropic Messages | `AVABENCH_API_KEY` |
| `qwen3.5-27b` | local vLLM 0.34 ([`environments/serving/`](environments/README.md#run-models)) | — |

```bash
export AVABENCH_API_BASE=https://<gateway>/v1  AVABENCH_API_KEY=...
bash scripts/02_behavior.sh glm-5.3
cat outputs/behavior/glm-5.3/supervisor_status.json        # progress
```

Model settings come from `environments/models.json`; each run writes `<family>_protocol.json`, a fingerprint covering settings, task list and data hashes. Running the command again resumes the run; `--resume` refuses to continue under a different protocol.

**3. Mechanism.** Download the pinned weights into `models/`, then run the full Stage 3 sequence. The script runs, in order: contexts → readouts → `d_prog` / `d_done` → layer selection → T1 readout tables → position-matched levels → single-step Add/Clamp with controls → closed-loop episodes → tables. Settings and expected runtimes are in [`stage3/README.md`](stage3/README.md).

```bash
hf download Qwen/Qwen3.5-27B --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir models/Qwen3.5-27B
hf download Qwen/Qwen3-8B    --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir models/Qwen3-8B
bash scripts/03_mechanism.sh qwen3.5-27b
bash scripts/03_mechanism.sh qwen3-8b
```

**4. Paper outputs.** Turns `outputs/` into the behavioral statistics, with paired contrasts using exact McNemar tests and cluster-bootstrap CIs. It also writes Figures 3–4 and Tables 2–10 of the paper. Each group runs as soon as its inputs exist. With the pinned `[analysis]` versions, the same records reproduce the paper's figure PDFs byte for byte. Figures 1–2 are drawn separately; their renderings are in `assets/`.

**Reproducibility.** Suites, certificates and replay contexts are deterministic and rebuild byte for byte. API sampling varies between runs, and GPU readouts and generation can differ slightly across hardware and library versions, so rates can move by small amounts.

## Citation

```bibtex
@misc{zhang2026localprogressmisleadsreachability,
      title={When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models}, 
      author={Shuyang Zhang and Zhichen Dong and Xiangtian Li and Tianying Ji and Chao Yang},
      year={2026},
      eprint={2612.17897},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.17897}, 
}
```
