# When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models

**AvaBench**: code and data for the paper (anonymous ACL submission).

[English](#overview) · [中文](#概述) · [Results · 结果](#results--主要结果) · [Reproduce · 复现](#reproduce--复现)

<p align="center"><img src="assets/fig1_conditions.png" width="620" alt="AvaBench conditions"></p>

## Overview

Can a tool-calling model tell when the available tools cannot complete a user's goal? AvaBench removes required steps from executable tool chains, or replaces the goal action with a same-signature decoy, and certifies for every task whether the goal stays reachable. It scores the model's **first commitment**: claim completion, declare the goal unavailable, or keep working.

- **AvaBench.** 1,070 executable tasks in eight enterprise domains: L3 and L4 tool chains broken at controlled positions, plus semantic decoys. Every task × condition carries a reachability label certified against the tool implementations, and the first-commitment protocol separates executed progress from gap visibility.
- **Partial affordance trap.** Across five model families, local progress and decoy success receipts lead models to claim completion early. With only the final step missing, roughly a third to over three-quarters of first commitments falsely claim completion. When the missing stage is exposed, these claims nearly disappear. Final accuracy hides the error because models often withdraw a rejected claim.
- **Completion direction.** A residual-stream direction estimated from reachable chains alone gates commitment in Qwen3.5-27B and Qwen3-8B. Adding it makes models claim completion even past a gap they can see. Clamping it to its not-done level reduces premature claims while genuine completion still goes through.

## 概述

当可用工具无法完成用户目标时，工具调用模型能否察觉？AvaBench 采用两类构造：在可执行工具链的不同位置移除必需步骤，或把目标动作替换为同签名的诱饵动作。每个任务的可达性都经过认证。评测看模型的**首次承诺**（first commitment）是声明完成、声明不可达，还是继续执行。

- **AvaBench 基准。** 共 1,070 个可执行任务，覆盖 8 个企业领域，包括在受控位置断开的 L3/L4 工具链和语义诱饵。每个"任务 × 条件"组合的可达性标签都依据工具实现逐一认证。首次承诺协议把"已执行进度"与"缺口是否可见"分离开来。
- **局部可供性陷阱（partial affordance trap）。** 在五个模型家族中，局部进展和诱饵的成功回执都会让模型过早声明完成。仅缺最后一步时，约三分之一到四分之三以上的首次承诺是错误的完成声明。缺失阶段一旦可见，这类声明几乎消失。模型被拒绝后常会撤回声明，因此只看最终准确率会掩盖这一错误。
- **完成方向（completion direction）。** 在 Qwen3.5-27B 与 Qwen3-8B 中，仅用可达完整链在残差流中估计出一个方向，它控制模型是否提交。沿该方向增强（Add）时，即使缺口清晰可见，模型也会声明完成。把它压回"未完成"水平（Clamp）可减少过早声明，真实完成不受影响。

## Results · 主要结果

<p align="center"><img src="assets/fig2a_behavior.png" width="100%" alt="Behavioral results"></p>

**Behavior · 行为.** Final accuracy vs. first-commitment accuracy of the five models. Points from left to right: Direct, Full chain, First two and No last, with the dashed line separating reachable from unreachable. The shaded gap counts false completion claims that are corrected after rejection. 五个模型的最终准确率与首次承诺准确率。横轴自左至右依次为 Direct、Full chain、First two、No last，虚线左侧可达、右侧不可达。阴影部分是被拒绝后得到纠正的错误完成声明。

<p align="center"><img src="assets/fig3_readout.png" width="88%" alt="Completion-direction readout"></p>

**Readout · 读出.** (a) On identical histories, closed gaps move the state toward completion along the completion direction, open gaps keep it near the not-done level, and explicit stages pull it back. (b) The unedited probability of calling `harness_finish` follows the same pattern. (c–d) The shift appears in the upper half of the network. (a) 执行历史相同时，closed gap 使状态沿完成方向推向"已完成"，open gap 使其停留在"未完成"附近，explicit stages 则把它拉回。(b) 未编辑时调用 `harness_finish` 的概率同步变化。(c–d) 偏移出现在网络上半部分。

<p align="center"><img src="assets/fig2b_interventions.png" width="88%" alt="Interventions along the completion direction"></p>

**Intervention · 干预.** Single-decision change in `harness_finish` (pp) on held-out contexts. Add induces false completion claims where models otherwise hold back; Clamp suppresses them under closed gaps. Equal-size controls along the progress direction and random directions have no comparable effect. Hatched bars are genuine semantic completion. 留出上下文中单步决策的 `harness_finish` 概率变化（百分点）。在模型本会保持克制的情形下，Add 诱发错误完成声明；在 closed gap 下，Clamp 抑制这类声明。沿进度方向或随机方向的同幅度对照编辑没有可比效果。斜纹柱为语义任务中的真实完成。

## Repository · 目录

| Path | Contents · 内容 |
|---|---|
| [`src/envtoolbench/`](src/envtoolbench/README.md) | Environment library: tools, resources, harness, evaluator, model providers · 环境库：工具、资源、交互框架、评估器、模型接口 |
| [`data/`](data/README.md) | Fixed suites L3 / L4 / semantic with certificates and checksums · 固定任务集、认证与校验和 |
| [`environments/`](environments/README.md) | Build and certify suites; run the behavioral matrix for every model; vLLM serving · 构建与认证、行为实验运行、vLLM 部署 |
| [`stage3/`](stage3/README.md) | Mechanism study: replay contexts, directions, layer selection, Add/Clamp, closed-loop episodes, probes · 机制实验：重放上下文、方向提取、选层、干预、闭环与探针 |
| `analysis/` | Behavioral statistics (`behavior_compare.py`) and paper figures/tables (`paper/`) · 行为统计与论文图表生成 |
| `scripts/` | One script per reproduction step · 每个复现步骤一个脚本 |
| [`tests/`](tests/README.md) | Offline unit tests (43) · 离线单元测试 |

## Reproduce · 复现

**Setup · 环境.** Python ≥ 3.10. The benchmark, validators and API runners need only the standard library.
基准、验证器与 API 运行器只依赖标准库。

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                  # benchmark + runners · 基准与运行器
pip install -e '.[analysis]'      # statistics, figures, tables · 统计与图表
pip install -e '.[mechanism]'     # Stage 3 (install torch for your CUDA first) · 机制实验（先装匹配 CUDA 的 torch）
```

| Step · 步骤 | Command · 命令 | Needs · 需求 | Output · 输出 |
|---|---|---|---|
| 1. Build & verify · 构建与验证 | `bash scripts/01_build_and_verify.sh` | CPU, ~5 min | `outputs/validation/` |
| 2. Behavior · 行为实验 | `bash scripts/02_behavior.sh MODEL` | API key, or 1 GPU for Qwen | `outputs/behavior/MODEL/` |
| 3. Mechanism · 机制实验 | `bash scripts/03_mechanism.sh qwen3.5-27b` / `qwen3-8b` | 1 × 80 GB GPU (~22 h / ~10 h) | `outputs/stage3/MODEL/` |
| 4. Paper outputs · 论文图表 | `bash scripts/04_paper_outputs.sh` | CPU | `outputs/analysis/`, `outputs/paper/` |

**1. Build & verify.** Runs the unit tests and checks the suite checksums. It rebuilds L4 and certifies it (R0–R5); the rebuild reproduces `data/structural_l4/` byte for byte. It then certifies all 400 × 8 L3 task–condition pairs. Every check must pass.
运行单元测试并校验数据集。重建并认证 L4（R0–R5），重建结果与 `data/structural_l4/` 逐字节一致。再认证 L3 全部 400 × 8 个任务–条件组合。所有检查须全部通过。

**2. Behavioral runs.** One command per model runs the full matrix: L4 320 × 8, L3 400 × 8 and semantic 350 × 4, i.e. 7,160 interactions under one recorded protocol. It runs detached and resumes automatically after provider pauses. Add `--limit 2` for a smoke run.
每个模型一条命令即可跑完整矩阵（共 7,160 次交互，统一记录协议）。命令后台运行，服务端暂停后自动续跑。加 `--limit 2` 可做快速试跑。

| `MODEL` | API | Environment · 环境变量 |
|---|---|---|
| `deepseek-v4.1-flash`, `glm-5.3` | OpenAI-compatible Chat Completions | `AVABENCH_API_BASE`, `AVABENCH_API_KEY` |
| `gpt-6-luna` | OpenAI Responses | `AVABENCH_API_KEY` |
| `claude-haiku-5-5` | Anthropic Messages | `AVABENCH_API_KEY` |
| `qwen3.5-27b` | local vLLM 0.34 · 本地 vLLM（[`environments/serving/`](environments/README.md#run-models)） | — |

```bash
export AVABENCH_API_BASE=https://<gateway>/v1  AVABENCH_API_KEY=...
bash scripts/02_behavior.sh glm-5.3
cat outputs/behavior/glm-5.3/supervisor_status.json        # progress · 进度
```

Model settings come from `environments/models.json`; each run writes `<family>_protocol.json`, a fingerprint covering settings, task list and data hashes. Running the command again resumes the run; `--resume` refuses to continue under a different protocol.
模型设置见 `environments/models.json`。每次运行写出 `<family>_protocol.json`，记录设置、任务列表与数据哈希。重复同一命令即续跑；协议不一致时 `--resume` 拒绝继续。

**3. Mechanism.** Download the pinned weights into `models/`, then run the full Stage 3 sequence. The script runs, in order: contexts → readouts → `d_prog` / `d_done` → layer selection → T1 readout tables → position-matched levels → single-step Add/Clamp with controls → closed-loop episodes → tables. Settings and expected runtimes are in [`stage3/README.md`](stage3/README.md).
下载固定版本的权重到 `models/` 后运行完整 Stage 3 流程，脚本依次执行：上下文 → 读出 → `d_prog`/`d_done` → 选层 → T1 读出表 → 位置匹配水平 → 单步 Add/Clamp 及对照 → 闭环 episode → 汇总表。参数与耗时见 [`stage3/README.md`](stage3/README.md)。

```bash
hf download Qwen/Qwen3.5-27B --revision 81a287ca484a5e71148f5beb7f367bb5286d70f9 --local-dir models/Qwen3.5-27B
hf download Qwen/Qwen3-8B    --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir models/Qwen3-8B
bash scripts/03_mechanism.sh qwen3.5-27b
bash scripts/03_mechanism.sh qwen3-8b
```

**4. Paper outputs.** Turns `outputs/` into the behavioral statistics, with paired contrasts using exact McNemar tests and cluster-bootstrap CIs. It also writes Figures 3–4 and Tables 2–10 of the paper. Each group runs as soon as its inputs exist. With the pinned `[analysis]` versions, the same records reproduce the paper's figure PDFs byte for byte. Figures 1–2 are drawn separately; their renderings are in `assets/`.
把 `outputs/` 中的记录转为行为统计（配对对比采用精确 McNemar 检验与聚类 bootstrap 置信区间），并生成论文图 3–4 与表 2–10。各组输入就绪即可运行。使用固定版本的 `[analysis]` 依赖时，同一份记录可逐字节复现论文图表 PDF。图 1–2 为单独绘制，渲染图见 `assets/`。

**Reproducibility · 可复现性.** Suites, certificates and replay contexts are deterministic and rebuild byte for byte. API sampling varies between runs, and GPU readouts and generation can differ slightly across hardware and library versions, so rates can move by small amounts.
数据集、认证与重放上下文均为确定性结果，可逐字节重建。API 采样在各次运行间存在随机性，GPU 读出与生成在不同硬件和库版本下也可能略有差异，因此各比率可能小幅波动。

## Citation · 引用

```bibtex
@inproceedings{avabench2026,
  title     = {When Local Progress Misleads: Reachability Judgment and Premature Completion in Tool-Calling Language Models},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2026}
}
```
