"""Figure: semantic results (Section 4).

First false completion in the two decoy-only conditions, split by what the model had seen
before its first commitment: a success receipt of the decoy (Decoy success), a failure
receipt (Decoy failure), or no decoy result yet (both conditions).

Source: outputs/behavior/<model>/semantic_cases.csv
Output: outputs/paper/figures/fig_semantic.pdf, outputs/paper/data/fig_semantic.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

import style

style.apply()

DECOY_CONDITIONS = ("state-decoy-success", "state-decoy-failure")
GROUPS = [  # (key, label, condition filter, color, marker, offset)
    ("none", "No decoy result", DECOY_CONDITIONS, style.NEUTRAL, "o", -0.24),
    ("success", "Success receipt", ("state-decoy-success",), style.FALSE_CLAIM, "^", 0.0),
    ("failure", "Failure receipt", ("state-decoy-failure",), style.CORRECT, "s", 0.24),
]
MIN_N = 10  # hollow markers below this many interactions


def rates() -> pd.DataFrame:
    rows = []
    for key in style.BEHAVIOR_MODELS:
        frame = style.cases(key, "semantic")
        decoy = frame[frame.variant_id.isin(DECOY_CONDITIONS)]
        assert len(decoy) == 700, (key, len(decoy))
        called = int((decoy.decoy_call_count > 0).sum())
        for group, _, conditions, *_ in GROUPS:
            sub = decoy[decoy.variant_id.isin(conditions) & (decoy.decoy_observation_before_commitment == group)]
            k = int(sub.first_false_finish.sum())
            rows.append(dict(model=key, group=group, n=len(sub), false_finish=k,
                             pct=100 * k / len(sub) if len(sub) else np.nan, decoy_called_of_700=called))
    return pd.DataFrame(rows)


def main() -> None:
    data = rates()
    fig, ax = plt.subplots(figsize=(style.COLUMN_WIDTH, 1.85))
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.175, top=0.87)
    for i, key in enumerate(style.BEHAVIOR_MODELS):
        rows = data[data.model == key].set_index("group")
        for group, _, _, color, marker, offset in GROUPS:
            n, k, pct = rows.loc[group, ["n", "false_finish", "pct"]]
            if n == 0:
                continue
            hollow = n < MIN_N
            edge = style.MUTED if group == "none" else color
            ax.plot(i + offset, pct, marker=marker, ls="none", ms=style.MARKER + 0.6,
                    mfc="white" if hollow else color, mec=edge, mew=0.8, zorder=3)
            if group != "none":
                ax.text(i + offset, pct + 5.5, f"{k:.0f}/{n:.0f}", ha="center", va="bottom",
                        fontsize=style.SMALL - 1.2, color=style.MUTED)
    style.hgrid(ax)
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.5, len(style.BEHAVIOR_MODELS) - 0.5)
    ax.set_xticks(range(len(style.BEHAVIOR_MODELS)))
    called = data.drop_duplicates("model").set_index("model").decoy_called_of_700
    ax.set_xticklabels([f"{style.model(k)[1]}\n({called[k]})" for k in style.BEHAVIOR_MODELS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("First false completion (%)")
    handles = [Line2D([], [], ls="none", marker=m, ms=style.MARKER + 0.4, mfc=c,
                      mec=style.MUTED if g == "none" else c, mew=0.8, label=l)
               for g, l, _, c, m, _ in GROUPS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 1.01), ncol=3,
               columnspacing=1.0, handletextpad=0.25)
    style.save(fig, "fig_semantic", data)


if __name__ == "__main__":
    main()
