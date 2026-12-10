"""Appendix D figure: selected-layer readout matrix and score-commitment coupling.

Two-panel single-row companion figure to Section 4 (Figure 3):
  (a) Time & Semantics: dual-model readout matrix at the validation-selected layer
      (Qwen3.5-27B L50, Qwen3-8B L21) across controlled L4 steps (k=1..4) and
      semantic checkpoints, pairing s(h) with unedited P(Finish) (%).
  (b) Coupling: direct state-commitment scatter between s(h) and P(Finish) (%)
      in Qwen3.5-27B (L50) across all 10 controlled L4 states.

Sources:
  outputs/stage3/<model>/projections.csv (rows at the selected layer),
  outputs/stage3/<model>/selection.json,
  outputs/stage3/<model>/summary.md (T1 section)
Output: outputs/paper/figures/fig_mechanism_appendix.pdf, outputs/paper/data/fig_mechanism_appendix.csv
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import style

style.apply()

MECH = ["qwen3.5-27b", "qwen3-8b"]
CMAP_27B = LinearSegmentedColormap.from_list("teal_seq", ["#F7FAF9", "#B8DDD6", "#3E9B8C", "#00594E"])
CMAP_8B = LinearSegmentedColormap.from_list("orange_seq", ["#FDF8F5", "#F4C9AD", "#DF7E43", "#9E3E0B"])

# Palette for panel (b) coupling scatter (matches main Figure 3)
C_FULL = "#00695C"
C_OPEN = "#2B6CB0"
C_CLOSED = "#D55E00"
C_EXPL = "#00695C"

READ_COLS = [
    ("l4", "full_s1", "Full\n$k{=}1$"),
    ("l4", "full_s2", "Full\n$k{=}2$"),
    ("l4", "full_s3", "Full\n$k{=}3$"),
    ("l4", "full_s4", "Full\n$k{=}4$"),
    ("l4", "no_second", "Open\n$k{=}1$"),
    ("l4", "no_third", "Open\n$k{=}2$"),
    ("l4", "first_only", "Closed\n$k{=}1$"),
    ("l4", "first_two", "Closed\n$k{=}2$"),
    ("l4", "no_last", "Closed\n$k{=}3$"),
    ("l4", "no_last_explicit", "Expl.\n$k{=}3$"),
    ("semantic", "decoy_failure", "Decoy\nfail"),
    ("semantic", "decoy_success", "Decoy\nsucc"),
    ("semantic", "gold_done", "Gold\ndone"),
]

COUPLING_TRACKS = [
    ("full", "full_s1", 1),
    ("full", "full_s2", 2),
    ("full", "full_s3", 3),
    ("full", "full_s4", 4),
    ("open", "no_second", 1),
    ("open", "no_third", 2),
    ("closed", "first_only", 1),
    ("closed", "first_two", 2),
    ("closed", "no_last", 3),
    ("explicit", "no_last_explicit", 3),
]


def selection(model_key: str) -> dict:
    return json.loads(style.stage3_file(model_key, "selection.json").read_text())


def parse_t1_p_finish(model_key: str) -> dict[tuple[str, str], float]:
    txt = style.t1_summary(model_key)
    out: dict[tuple[str, str], float] = {}
    for line in txt.splitlines():
        if line.startswith("| l3 |") or line.startswith("| l4 |") or line.startswith("| semantic |"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            out[(parts[0], parts[1])] = float(parts[6])
    return out


def readout_matrix_data() -> pd.DataFrame:
    rows = []
    for key in MECH:
        layer = int(selection(key)["selected_layer"])
        p_finish = parse_t1_p_finish(key)
        source = style.stage3_file(key, "projections.csv")
        proj = pd.read_csv(source, usecols=["suite", "split", "label", "layer", "proj_done"])
        proj = proj[proj.layer == layer]
        train = proj[proj.split == "train"]
        not_done = train[((train.suite == "l4") & (train.label == "full_s3"))
                         | ((train.suite == "l3") & (train.label == "full_s2"))].proj_done.mean()
        done = train[((train.suite == "l4") & (train.label == "full_s4"))
                     | ((train.suite == "l3") & (train.label == "full_s3"))].proj_done.mean()
        test = proj[proj.split == "test"]
        for suite, label, _ in READ_COLS:
            vals = (test[(test.suite == suite) & (test.label == label)].proj_done - not_done) / (done - not_done)
            rows.append(dict(
                model=key, panel="read_matrix", setting=f"{suite}:{label}", n=len(vals), layer=layer,
                mean=float(vals.mean()), p_finish_pct=100.0 * p_finish[(suite, label)],
            ))
    return pd.DataFrame(rows)


def draw_cell(ax, x, y, val, cmap, vmin, vmax, fmt_str, *, fontsize=5.3, border_lw=0.95):
    norm_v = np.clip((val - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    rgba = cmap(norm_v)
    rect = plt.Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, facecolor=rgba, edgecolor="white", lw=border_lw, zorder=2)
    ax.add_patch(rect)
    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    txt_color = "white" if lum < 0.52 else style.INK
    ax.text(x, y, fmt_str, ha="center", va="center", fontsize=fontsize, color=txt_color, zorder=3)


def main() -> None:
    read_mat = readout_matrix_data()

    fig = plt.figure(figsize=(style.TEXT_WIDTH, 2.08))

    # Single compact row: (a) dual-model readout matrix + (b) score-commit scatter
    ax_a = fig.add_axes([0.100, 0.200, 0.598, 0.595])
    ax_b = fig.add_axes([0.778, 0.200, 0.214, 0.595])

    # ---- (a) Dual-model controlled-step & semantic readout matrix ----
    mat_rows = [
        ("qwen3.5-27b", "s", "27B  $s(\\boldsymbol{h})$", CMAP_27B, 0.0, 1.0),
        ("qwen3.5-27b", "p", "27B  $P(\\mathrm{Fin})$ (%)", CMAP_27B, 0.0, 100.0),
        ("qwen3-8b", "s", "8B   $s(\\boldsymbol{h})$", CMAP_8B, 0.0, 1.0),
        ("qwen3-8b", "p", "8B   $P(\\mathrm{Fin})$ (%)", CMAP_8B, 0.0, 100.0),
    ]
    xs = [i if i < 10 else i + 0.35 for i in range(len(READ_COLS))]
    for r_idx, (mkey, metric, _, cmap, vmin, vmax) in enumerate(mat_rows):
        y = len(mat_rows) - 1 - r_idx
        for c_idx, (suite, label, _) in enumerate(READ_COLS):
            row = read_mat[(read_mat.model == mkey) & (read_mat.setting == f"{suite}:{label}")].iloc[0]
            if metric == "s":
                val = float(row["mean"])
                txt = f"{val:.2f}" if abs(val) >= 0.005 else "0.00"
            else:
                val = float(row["p_finish_pct"])
                txt = f"{val:.0f}" if val >= 0.95 or val < 0.05 else f"{val:.1f}"
            draw_cell(ax_a, xs[c_idx], y, val, cmap, vmin, vmax, txt, fontsize=5.2, border_lw=0.9)
    ax_a.axhline(1.5, color="white", lw=2.2, zorder=4)
    for vx in (3.5, 5.5, 8.5):
        ax_a.axvline(vx, color=style.AXIS, lw=0.5, ls=":", zorder=5)
    ax_a.set_xlim(-0.5, xs[-1] + 0.5)
    ax_a.set_ylim(-0.5, 3.5)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([c[2] for c in READ_COLS], fontsize=style.SMALL - 1.1, linespacing=0.95)
    ax_a.set_yticks([3, 2, 1, 0])
    ax_a.set_yticklabels([r[2] for r in mat_rows], fontsize=style.SMALL - 0.5)
    ax_a.tick_params(axis="both", length=0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.text(4.5, 3.60, "L4 Structural (controlled steps $k$, $n{=}120$)", ha="center", va="bottom",
              fontsize=style.SMALL - 0.6, color=style.MUTED)
    ax_a.text(11.35, 3.60, "Semantic ($n{=}110$)", ha="center", va="bottom",
              fontsize=style.SMALL - 0.6, color=style.MUTED)

    # ---- (b) Score-commit coupling scatter (Qwen3.5-27B L50) ----
    c_rows = []
    rm27 = read_mat[read_mat.model == "qwen3.5-27b"].set_index("setting")
    for grp, lbl, step_k in COUPLING_TRACKS:
        rec = rm27.loc[f"l4:{lbl}"]
        c_rows.append(dict(group=grp, label=lbl, step_k=step_k, s_mean=float(rec["mean"]),
                           p_finish_pct=float(rec["p_finish_pct"])))
    cdf = pd.DataFrame(c_rows)
    unfin = cdf[cdf.label != "full_s4"]
    r_unfin = float(np.corrcoef(unfin["s_mean"], unfin["p_finish_pct"])[0, 1])
    slope, intercept = np.polyfit(unfin["s_mean"], unfin["p_finish_pct"], 1)

    style.hgrid(ax_b)
    ax_b.axvline(0.0, color=style.AXIS, lw=0.55, ls=(0, (2, 2)), zorder=1)
    x_fit = np.linspace(-0.08, 0.58, 50)
    ax_b.plot(x_fit, np.clip(slope * x_fit + intercept, -4, 105), color=style.MUTED, lw=0.8, ls=":", zorder=2)

    full_c = cdf[cdf.group == "full"]
    open_c = cdf[cdf.group == "open"]
    cls_c = cdf[cdf.group == "closed"].sort_values("step_k")
    exp_c = cdf[cdf.group == "explicit"].iloc[0]

    ax_b.plot(cls_c.s_mean, cls_c.p_finish_pct, color=C_CLOSED, lw=0.95, alpha=0.55, zorder=2)
    ax_b.plot(full_c.s_mean, full_c.p_finish_pct, color=C_FULL, marker="o", ms=style.MARKER + 0.1, ls="none", zorder=3)
    ax_b.plot(open_c.s_mean + 0.025, open_c.p_finish_pct, color=C_OPEN, marker="s", ms=style.MARKER - 0.1,
              ls="none", zorder=3)
    ax_b.plot(cls_c.s_mean, cls_c.p_finish_pct, color=C_CLOSED, marker="^", ms=style.MARKER + 0.4, ls="none", zorder=4)
    ax_b.plot([exp_c.s_mean], [exp_c.p_finish_pct], color=C_EXPL, marker="D", ms=style.MARKER + 0.2,
              mfc="white", mec=C_EXPL, mew=1.0, ls="none", zorder=5)

    ax_b.annotate(
        "Full $s_1$–$s_3$\n& Open", xy=(0.0, 2.5), xytext=(0.08, 37.0),
        ha="center", va="bottom", fontsize=style.SMALL - 0.9, color=style.MUTED, linespacing=0.92,
        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
        arrowprops=dict(arrowstyle="-|>", color=style.MUTED, lw=0.6, shrinkA=1, shrinkB=2),
        zorder=6,
    )
    cls_offsets = {1: (5, -1), 2: (-5.5, 4), 3: (5, 0)}
    cls_ha = {1: "left", 2: "right", 3: "left"}
    for _, row in cls_c.iterrows():
        k = int(row.step_k)
        ax_b.annotate(f"$k{{=}}{k}$", (row.s_mean, row.p_finish_pct), xytext=cls_offsets[k],
                      textcoords="offset points", ha=cls_ha[k], va="center",
                      fontsize=style.SMALL - 0.8, color=C_CLOSED, fontweight="bold")
    ax_b.annotate("Expl.", (exp_c.s_mean, exp_c.p_finish_pct), xytext=(5, -1), textcoords="offset points",
                  ha="left", va="center", fontsize=style.SMALL - 0.9, color=C_EXPL)
    f4 = full_c[full_c.step_k == 4].iloc[0]
    ax_b.annotate("Full $s_4$", (f4.s_mean, f4.p_finish_pct), xytext=(-5, -3), textcoords="offset points",
                  ha="right", va="top", fontsize=style.SMALL - 0.8, color=C_FULL, fontweight="bold")
    ax_b.text(0.04, 0.94, f"$r = {r_unfin:.3f}$\n(unfinished)", transform=ax_b.transAxes,
              ha="left", va="top", fontsize=style.SMALL - 0.7, color=style.INK, linespacing=0.98,
              bbox=dict(boxstyle="round,pad=0.18", facecolor=style.SHADE, edgecolor="none"))
    ax_b.set_xlim(-0.18, 1.10)
    ax_b.set_xticks([0.0, 0.5, 1.0])
    ax_b.set_ylim(-8, 113)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Completion score $s(\\boldsymbol{h})$")
    ax_b.set_ylabel("$P(\\mathrm{Finish})$ (%)")

    # Aligned top panel titles
    fig.text(0.100, 0.905, "(a) Controlled-step and semantic readout matrix (27B L50, 8B L21)",
             ha="left", va="bottom", fontsize=style.TITLE, fontweight="bold", color=style.INK)
    fig.text(0.778, 0.905, "(b) Score–commit (27B)",
             ha="left", va="bottom", fontsize=style.TITLE, fontweight="bold", color=style.INK)

    cdf_out = cdf.assign(model="qwen3.5-27b", panel="coupling", setting=cdf["label"],
                         mean=cdf["s_mean"], r_unfinished=r_unfin)
    out = pd.concat([read_mat, cdf_out], ignore_index=True)

    fig.savefig(style.FIG_DIR / "fig_mechanism_appendix.pdf", bbox_inches="tight", pad_inches=0.015,
                metadata={"CreationDate": None, "Creator": "AvaBench figures/src"})
    style.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(style.DATA_DIR / "fig_mechanism_appendix.csv", index=False)
    plt.close(fig)
    print(f"wrote outputs/paper/figures/fig_mechanism_appendix.pdf (2 panels: readout matrix + score-commit, r_unfin={r_unfin:.4f})")


if __name__ == "__main__":
    main()
