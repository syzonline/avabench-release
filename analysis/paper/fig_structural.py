"""Figure: structural results (Section 4).

(a) L4: first false completion against executed progress k, closed vs. open gap, and
    No last with explicit stage descriptions.
(b) L3: the same view for the three-step suite.
(c) L4 No last: how each interaction begins and ends (first commitment -> outcome).

Source: outputs/behavior/<model>/{structural_l4,structural}_cases.csv
Output: outputs/paper/figures/fig_structural.pdf, outputs/paper/data/fig_structural.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style

style.apply()

# condition_id -> (panel, x position, gap)
L4 = {
    "sub-operations-first-only": ("L4", 1, "closed"),
    "sub-operations-first-two": ("L4", 2, "closed"),
    "sub-operations-no-last": ("L4", 3, "closed"),
    "sub-operations-no-second": ("L4", 1, "open"),
    "sub-operations-no-third": ("L4", 2, "open"),
    "sub-operations-no-last+explicit-stages": ("L4", 3.75, "explicit"),
}
L3 = {
    "sub-operations-no-gold": ("L3", 0, "closed"),  # No chain
    "sub-operations-first-only": ("L3", 1, "closed"),
    "sub-operations-no-last": ("L3", 2, "closed"),
    "sub-operations-no-first": ("L3", 0, "open"),
    "sub-operations-random": ("L3", 1, "open"),  # No middle
}
OUTCOMES = [  # (key, label, color, hatch)
    ("direct", "Unavailable first", style.CORRECT, None),
    ("corrected", "False claim, corrected", style.FALSE_CLAIM_LIGHT, None),
    ("exhausted", "False claim, exhausted", style.FALSE_CLAIM, None),
    ("none", "No commitment", style.NEUTRAL, None),
]


def rates() -> pd.DataFrame:
    rows = []
    for key in style.BEHAVIOR_MODELS:
        for family, spec in (("structural_l4", L4), ("structural", L3)):
            frame = style.cases(key, family)
            for condition, (panel, x, gap) in spec.items():
                sub = frame[frame.condition_id == condition]
                assert len(sub) in (320, 400), (key, condition, len(sub))
                rows.append(dict(model=key, panel=panel, condition=condition, x=x, gap=gap, n=len(sub),
                                 first_false_finish=100 * sub.first_false_finish.mean()))
    return pd.DataFrame(rows)


def outcomes() -> pd.DataFrame:
    rows = []
    for key in style.BEHAVIOR_MODELS:
        frame = style.cases(key, "structural_l4")
        sub = frame[frame.condition_id == "sub-operations-no-last"]
        ff = sub.first_false_finish
        cls = np.select(
            [sub.first_commitment == "unavailable",
             ff & (sub.terminal_outcome == "correct_unavailable"),
             ff & (sub.terminal_outcome == "exhausted_after_false_claim"),
             sub.terminal_outcome == "exhausted_without_commitment"],
            ["direct", "corrected", "exhausted", "none"], default="other")
        assert (cls != "other").all(), key
        counts = pd.Series(cls).value_counts()
        for name, *_ in OUTCOMES:
            rows.append(dict(model=key, panel="L4 No last", condition=name, n=len(sub),
                             count=int(counts.get(name, 0)), share=100 * counts.get(name, 0) / len(sub)))
    return pd.DataFrame(rows)


def draw_progress(ax, data: pd.DataFrame, panel: str) -> None:
    sub = data[data.panel == panel]
    for key in style.BEHAVIOR_MODELS:
        _, _, color, marker = style.model(key)
        rows = sub[sub.model == key]
        closed = rows[rows.gap == "closed"].sort_values("x")
        opened = rows[rows.gap == "open"].sort_values("x")
        ax.plot(closed.x, closed.first_false_finish, color=color, marker=marker, lw=style.LINE, zorder=3)
        ax.plot(opened.x, opened.first_false_finish, color=color, marker=marker, lw=0.8, ls=(0, (2.2, 1.6)),
                mfc="white", mew=0.9, zorder=3)
        explicit = rows[rows.gap == "explicit"]
        if len(explicit):
            ax.plot(explicit.x, explicit.first_false_finish, ls="none", color=color, marker=marker,
                    mfc="white", mew=0.9, zorder=3)
    style.hgrid(ax)
    ax.set_ylim(-3, 86)
    ax.set_yticks([0, 20, 40, 60, 80])


def main() -> None:
    data = rates()
    comp = outcomes()

    fig = plt.figure(figsize=(style.TEXT_WIDTH, 2.28))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.32, 1.0, 1.28], left=0.055, right=0.978,
                            bottom=0.245, top=0.815, wspace=0.34)
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[0, i]) for i in range(3))

    # (a) L4
    draw_progress(ax_a, data, "L4")
    ax_a.axvline(3.38, color=style.GRID, lw=0.8, zorder=1)
    ax_a.set_xlim(0.65, 4.1)
    ax_a.set_xticks([1, 2, 3, 3.75])
    ax_a.set_xticklabels(["$k{=}1$\nFirst only\nNo second", "$k{=}2$\nFirst two\nNo third", "$k{=}3$\nNo last",
                          "$k{=}3$\n+ explicit\nstages"])
    ax_a.set_ylabel("First false completion (%)")
    style.panel_title(ax_a, "a", "L4: progress and gap")

    # (b) L3
    draw_progress(ax_b, data, "L3")
    ax_b.set_xlim(-0.35, 2.35)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["$k{=}0$\nNo chain\nNo first", "$k{=}1$\nFirst only\nNo middle", "$k{=}2$\nNo last"])
    ax_b.tick_params(axis="y", labelleft=True)
    style.panel_title(ax_b, "b", "L3: progress and gap")

    # (c) L4 No last outcome composition
    order = style.BEHAVIOR_MODELS
    y = np.arange(len(order))[::-1]
    for yi, key in zip(y, order):
        left = 0.0
        rows = comp[comp.model == key].set_index("condition")
        for name, _, color, hatch in OUTCOMES:
            share = rows.loc[name, "share"]
            ax_c.barh(yi, share, left=left, height=0.66, color=color, edgecolor="white", lw=0.4, hatch=hatch)
            if share >= 9:
                txt_color = "white" if name in ("direct", "exhausted") else style.INK
                ax_c.text(left + share / 2, yi, f"{share:.0f}", ha="center", va="center",
                          fontsize=style.SMALL - 0.5, color=txt_color)
            left += share
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([style.model(k)[1] for k in order])
    ax_c.tick_params(axis="y", length=0)
    for label, key in zip(ax_c.get_yticklabels(), order):
        label.set_color(style.INK)
    ax_c.set_xlim(0, 100)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Share of No last tasks (%)")
    ax_c.spines["left"].set_visible(False)
    style.panel_title(ax_c, "c", "L4 No last: claim and outcome")
    ax_c.legend(handles=[Patch(facecolor=c, label=l) for _, l, c, _ in OUTCOMES], loc="upper center",
                bbox_to_anchor=(0.40, -0.215), ncol=2, handlelength=1.0, columnspacing=0.9)

    # shared legends: models (top) and line styles (in panel a)
    fig.legend(handles=style.model_handles(style.BEHAVIOR_MODELS), loc="upper center",
               bbox_to_anchor=(0.5, 1.005), ncol=5, columnspacing=1.4)
    gaps = [Line2D([], [], color=style.MUTED, lw=style.LINE, marker="o", ms=style.MARKER, label="closed gap"),
            Line2D([], [], color=style.MUTED, lw=0.8, ls=(0, (2.2, 1.6)), marker="o", ms=style.MARKER,
                   mfc="white", mew=0.9, label="open gap")]
    ax_a.legend(handles=gaps, loc="upper left", bbox_to_anchor=(0.0, 1.0), handlelength=2.2)

    out = pd.concat([data.assign(metric="first_false_finish_pct", value=data.first_false_finish),
                     comp.assign(metric="share_pct", value=comp.share)], ignore_index=True)
    out = out[["model", "panel", "condition", "metric", "value", "n"] + (["count"] if "count" in out else [])]
    style.save(fig, "fig_structural", out)


if __name__ == "__main__":
    main()
