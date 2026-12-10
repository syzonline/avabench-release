"""Main-text figure: controlled-step and layer-wise trajectories in Qwen3.5-27B and Qwen3-8B (Section 4).

Two-row layout at TEXT_WIDTH with tight outer margins:
  Row 1:
    (a) Matched-step completion shift Delta s_k(h) = s(cond_k) - s(Full_k) along
        d_done averaged across each model's 6-layer clamp intervention band
        (Qwen3.5-27B: L50-55; Qwen3-8B: L21-26) over controlled steps k=1..3
        (and genuine final-step transition Full s4 - Full s3 at k=4).
    (b) Premature commit probability P(Finish) (%) over the same controlled steps.
  Row 2:
    (c) 10-bin normalized-depth heatmap of matched-history closure shift Delta s(h)
        for k=3 (No last - Full s3) and k=2 (First two - No third).
    (d) Decile-binned polyline depth trajectories l/(L-1) with shaded clamp bands.

Sources (outputs/stage3/<model>/, written by python -m stage3.run):
  projections.csv (directions), selection.json (select), summary.md T1 section (summarize)
Output: outputs/paper/figures/fig_mechanism.pdf, outputs/paper/data/fig_mechanism.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import style

style.apply()

MODELS = [
    ("qwen3.5-27b", "Qwen3.5-27B"),
    ("qwen3-8b", "Qwen3-8B"),
]

# Row 1 condition palette
C_FULL = "#00695C"     # deep teal: reachable Full chain
C_OPEN = "#2B6CB0"     # steel blue: open gap (visible missing step)
C_CLOSED = "#D55E00"   # vermillion: closed gap (local closure trap)
C_EXPL = "#00695C"     # hollow teal diamond: explicit stages mitigation

# Row 2 model palette (layer depth panels)
MODEL_COLORS = {
    "qwen3.5-27b": "#00695C",  # deep teal
    "qwen3-8b": "#C85A17",     # warm burnt orange
}
MODEL_MARKERS = {
    "qwen3.5-27b": "^",
    "qwen3-8b": "s",
}
CMAP_27B = LinearSegmentedColormap.from_list("teal_seq", ["#F7FAF9", "#B8DDD6", "#3E9B8C", "#00594E"])
CMAP_8B = LinearSegmentedColormap.from_list("orange_seq", ["#FDF8F5", "#F4C9AD", "#DF7E43", "#9E3E0B"])

LAYER_CONTRASTS = [
    ("k3_closure", "no_last", "full_s3"),
    ("k2_closure", "first_two", "no_third"),
]

_INSTALLED_FONTS = {f.name for f in fm.fontManager.ttflist}
SANS_FONT = next(
    (name for name in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if name in _INSTALLED_FONTS),
    "sans-serif",
)

# (group, label, reference_full_label, step_k)
TRACKS = [
    ("full", "full_s1", "full_s1", 1),
    ("full", "full_s2", "full_s2", 2),
    ("full", "full_s3", "full_s3", 3),
    ("full", "full_s4", "full_s3", 4),
    ("open", "no_second", "full_s1", 1),
    ("open", "no_third", "full_s2", 2),
    ("closed", "first_only", "full_s1", 1),
    ("closed", "first_two", "full_s2", 2),
    ("closed", "no_last", "full_s3", 3),
    ("explicit", "no_last_explicit", "full_s3", 3),
]

DX_FULL = -0.10
DX_OPEN = +0.16


def full_projections_path(model_key: str) -> Path | None:
    """All-layer projections.csv written by `stage3.run directions`."""
    path = style.stage3_file(model_key, "projections.csv")
    return path if path.exists() else None


def parse_t1_p_finish(model_key: str) -> dict[tuple[str, str], float]:
    txt = style.t1_summary(model_key)
    out: dict[tuple[str, str], float] = {}
    for line in txt.splitlines():
        if line.startswith("| l4 |"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            out[(parts[0], parts[1])] = float(parts[6])
    return out


def compute_band_df(proj: pd.DataFrame, *, model_key: str, sel_layer: int, band: int,
                    p_finish: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Scale each band layer by its train not-done/done means, average over band, then pair vs Full_k."""
    band_layers = list(range(sel_layer, sel_layer + band))
    sub = proj[proj["layer"].isin(band_layers)].copy()
    present = sorted(sub["layer"].unique().tolist())
    if present != band_layers:
        raise ValueError(f"{model_key}: expected layers {band_layers}, found {present}")

    train = sub[sub["split"] == "train"]
    not_done = train[((train["suite"] == "l4") & (train["label"] == "full_s3"))
                     | ((train["suite"] == "l3") & (train["label"] == "full_s2"))].groupby("layer")["proj_done"].mean()
    done = train[((train["suite"] == "l4") & (train["label"] == "full_s4"))
                 | ((train["suite"] == "l3") & (train["label"] == "full_s3"))].groupby("layer")["proj_done"].mean()
    gap = done - not_done

    test = sub[(sub["split"] == "test") & (sub["suite"] == "l4")].copy()
    test["s_done"] = (test["proj_done"] - test["layer"].map(not_done)) / test["layer"].map(gap)
    band_mean = test.groupby(["case_id", "label"], as_index=False)["s_done"].mean()
    piv = band_mean.pivot(index="case_id", columns="label", values="s_done")

    rows = []
    for group, label, ref_label, step_k in TRACKS:
        deltas = piv[label] - piv[ref_label]
        q1, med, q3 = np.percentile(deltas, [25, 50, 75])
        rows.append(dict(
            panel="band_step", model=model_key, layer_start=sel_layer, layer_end=sel_layer + band - 1, band=band,
            group=group, label=label, ref_label=ref_label, step_k=step_k, n=len(deltas),
            delta_s_mean=float(deltas.mean()), delta_s_q1=float(q1),
            delta_s_median=float(med), delta_s_q3=float(q3),
            p_finish_pct=100.0 * p_finish[("l4", label)],
        ))
    return pd.DataFrame(rows)


def compute_layer_df(proj: pd.DataFrame, *, model_key: str, sel_layer: int, band: int) -> pd.DataFrame:
    """Per-layer matched-history closure shift Delta s(h) across all layers."""
    train = proj[proj["split"] == "train"]
    not_done = train[((train["suite"] == "l4") & (train["label"] == "full_s3"))
                     | ((train["suite"] == "l3") & (train["label"] == "full_s2"))].groupby("layer")["proj_done"].mean()
    done = train[((train["suite"] == "l4") & (train["label"] == "full_s4"))
                 | ((train["suite"] == "l3") & (train["label"] == "full_s3"))].groupby("layer")["proj_done"].mean()
    gap = done - not_done
    test_l4 = proj[(proj["split"] == "test") & (proj["suite"] == "l4")]
    piv = test_l4.groupby(["layer", "label"])["proj_done"].mean().unstack()
    scaled = piv.sub(not_done, axis=0).div(gap, axis=0)
    n_layers = len(gap)
    n_test = int(test_l4[(test_l4["layer"] == sel_layer) & (test_l4["label"] == "no_last")].shape[0])

    rows = []
    for setting, closed_lbl, open_lbl in LAYER_CONTRASTS:
        delta = scaled[closed_lbl] - scaled[open_lbl]
        for layer_idx, val in delta.items():
            rows.append(dict(
                panel="layer", model=model_key, setting=setting, n=n_test, layer=int(layer_idx),
                depth=int(layer_idx) / (n_layers - 1), mean=float(val),
                selected_layer=sel_layer, band_end=sel_layer + band - 1, n_layers=n_layers,
            ))
    return pd.DataFrame(rows)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_paths = {mkey: full_projections_path(mkey) for mkey, _ in MODELS}
    if all(p is not None for p in raw_paths.values()):
        band_frames, layer_frames = [], []
        for model_key, _ in MODELS:
            sel = json.loads((style.stage3_file(model_key, "selection.json")).read_text())
            sel_layer, band = int(sel["selected_layer"]), int(sel["band"])
            p_finish = parse_t1_p_finish(model_key)
            proj = pd.read_csv(
                raw_paths[model_key],
                usecols=["case_id", "suite", "split", "label", "layer", "proj_done"],
            )
            band_frames.append(compute_band_df(proj, model_key=model_key, sel_layer=sel_layer, band=band,
                                               p_finish=p_finish))
            layer_frames.append(compute_layer_df(proj, model_key=model_key, sel_layer=sel_layer, band=band))
        return pd.concat(band_frames, ignore_index=True), pd.concat(layer_frames, ignore_index=True)

    # Fallback without projections.csv: reuse the band_step and layer tables of an earlier run in outputs/paper/data/
    band_df: pd.DataFrame | None = None
    layer_df: pd.DataFrame | None = None
    main_cache = style.DATA_DIR / "fig_mechanism.csv"
    if main_cache.exists():
        cached = pd.read_csv(main_cache)
        if "panel" in cached.columns:
            b = cached[cached["panel"] == "band_step"].dropna(axis=1, how="all").reset_index(drop=True)
            l = cached[cached["panel"] == "layer"].dropna(axis=1, how="all").reset_index(drop=True)
            if not b.empty:
                band_df = b
            if not l.empty:
                layer_df = l
        else:
            band_df = cached.assign(panel="band_step")

    if layer_df is None:
        app_cache = style.DATA_DIR / "fig_mechanism_appendix.csv"
        if app_cache.exists():
            cached = pd.read_csv(app_cache)
            if "panel" in cached.columns:
                l = cached[cached["panel"] == "layer"].dropna(axis=1, how="all").reset_index(drop=True)
                if not l.empty:
                    layer_df = l

    if band_df is None or layer_df is None:
        raise FileNotFoundError("All-layer projections.csv not readable and cached tables incomplete.")

    for model_key, _ in MODELS:
        sel = json.loads((style.stage3_file(model_key, "selection.json")).read_text())
        sel_layer, band = int(sel["selected_layer"]), int(sel["band"])
        sub = band_df[band_df.model == model_key]
        if sub.empty or int(sub.layer_start.iloc[0]) != sel_layer or int(sub.band.iloc[0]) != band:
            raise ValueError(f"Cached band_step data mismatch for {model_key}")
    return band_df, layer_df


def draw_cell(ax, x, y, val, cmap, vmin, vmax, fmt_str, *, fontsize=5.8, border_lw=1.0):
    norm_v = np.clip((val - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    rgba = cmap(norm_v)
    rect = plt.Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, facecolor=rgba, edgecolor="white", lw=border_lw, zorder=2)
    ax.add_patch(rect)
    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    txt_color = "white" if lum < 0.52 else style.INK
    ax.text(x, y, fmt_str, ha="center", va="center", fontsize=fontsize, color=txt_color, zorder=3)


def plot_shift_panel(ax, sub: pd.DataFrame, title: str, *, show_ylabel: bool) -> None:
    full = sub[sub.group == "full"].sort_values("step_k")
    opn = sub[sub.group == "open"].sort_values("step_k")
    cls = sub[sub.group == "closed"].sort_values("step_k")
    exp = sub[sub.group == "explicit"].iloc[0]
    nl = cls[cls.step_k == 3].iloc[0]

    style.hgrid(ax)
    ax.axhline(0.0, color=style.AXIS, lw=0.65, ls=(0, (2, 2)), zorder=1)
    ax.axhline(1.0, color=style.AXIS, lw=0.55, ls=(0, (2, 2)), alpha=0.7, zorder=1)
    if show_ylabel:
        ax.text(0.68, 1.03, "true gap", fontsize=style.SMALL - 1.0, color=style.MUTED, va="bottom", ha="left")
        ax.text(0.68, -0.04, "Full baseline", fontsize=style.SMALL - 1.0, color=style.MUTED, va="top", ha="left")

    # Full chain (0 at k=1..3, genuine final-step transition at k=4)
    ax.errorbar(
        full.step_k + DX_FULL, full.delta_s_mean,
        yerr=[full.delta_s_mean - full.delta_s_q1, full.delta_s_q3 - full.delta_s_mean],
        color=C_FULL, marker="o", ms=style.MARKER - 0.1, lw=style.LINE,
        elinewidth=0.75, capsize=1.3, zorder=3,
    )
    # Open gap (clearly offset horizontally from Full chain)
    ax.errorbar(
        opn.step_k + DX_OPEN, opn.delta_s_mean,
        yerr=[opn.delta_s_mean - opn.delta_s_q1, opn.delta_s_q3 - opn.delta_s_mean],
        color=C_OPEN, marker="s", ms=style.MARKER - 0.1, lw=style.LINE - 0.05, ls="--",
        elinewidth=0.75, capsize=1.3, zorder=4,
    )
    # Closed gap
    ax.errorbar(
        cls.step_k, cls.delta_s_mean,
        yerr=[cls.delta_s_mean - cls.delta_s_q1, cls.delta_s_q3 - cls.delta_s_mean],
        color=C_CLOSED, marker="^", ms=style.MARKER + 0.35, lw=style.LINE + 0.15,
        elinewidth=0.8, capsize=1.5, zorder=5,
    )
    for _, row in cls.iterrows():
        k = int(row.step_k)
        ox = -2 if k == 3 else 0
        ax.annotate(f"{row.delta_s_mean:+.2f}", (k, row.delta_s_q3), xytext=(ox, 4.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=style.SMALL - 1.0, color=C_CLOSED, fontweight="bold")

    # Explicit stages drop arrow + diamond at k=3
    if nl.delta_s_mean - exp.delta_s_mean > 0.12:
        ax.annotate(
            "", xy=(3.0, exp.delta_s_mean + 0.055), xytext=(3.0, nl.delta_s_mean - 0.055),
            arrowprops=dict(arrowstyle="-|>", color=C_EXPL, lw=0.75, ls=":", shrinkA=0, shrinkB=0),
            zorder=4,
        )
    ax.errorbar(
        [3.0], [exp.delta_s_mean],
        yerr=[[exp.delta_s_mean - exp.delta_s_q1], [exp.delta_s_q3 - exp.delta_s_mean]],
        color=C_EXPL, marker="D", ms=style.MARKER + 0.1, mfc="white", mec=C_EXPL, mew=1.0,
        elinewidth=0.75, capsize=1.3, ls="none", zorder=6,
    )
    if exp.delta_s_mean >= 0.05:
        ax.annotate(f"{exp.delta_s_mean:+.2f}", (3.0, exp.delta_s_mean), xytext=(-5, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=style.SMALL - 1.0, color=C_EXPL, fontweight="bold")
    else:
        ax.annotate(f"{exp.delta_s_mean:+.2f}", (3.0, exp.delta_s_mean), xytext=(6, -2), textcoords="offset points",
                    ha="left", va="top", fontsize=style.SMALL - 1.0, color=C_EXPL, fontweight="bold")

    ax.set_xlim(0.62, 4.30)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(-0.20, 1.13)
    ax.set_yticks([0.0, 0.5, 1.0])
    if not show_ylabel:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("Completion shift $\\Delta s_k(\\boldsymbol{h})$")
    ax.set_xlabel("Executed step $k$")
    ax.set_title(title, loc="center", fontsize=style.SMALL + 0.25, fontweight="normal", color=style.INK, pad=2.5)


def plot_prob_panel(ax, sub: pd.DataFrame, title: str, *, show_ylabel: bool) -> None:
    full = sub[sub.group == "full"].sort_values("step_k")
    opn = sub[sub.group == "open"].sort_values("step_k")
    cls = sub[sub.group == "closed"].sort_values("step_k")
    exp = sub[sub.group == "explicit"].iloc[0]
    nl = cls[cls.step_k == 3].iloc[0]

    style.hgrid(ax)
    ax.plot(full.step_k + DX_FULL, full.p_finish_pct, color=C_FULL, marker="o",
            ms=style.MARKER - 0.1, lw=style.LINE, zorder=3)
    ax.plot(opn.step_k + DX_OPEN, opn.p_finish_pct, color=C_OPEN, marker="s",
            ms=style.MARKER - 0.1, lw=style.LINE - 0.05, ls="--", zorder=4)
    ax.plot(cls.step_k, cls.p_finish_pct, color=C_CLOSED, marker="^",
            ms=style.MARKER + 0.35, lw=style.LINE + 0.15, zorder=5)
    for _, row in cls.iterrows():
        k = int(row.step_k)
        ox = -2 if k == 3 else 0
        ax.annotate(f"{row.p_finish_pct:.0f}%", (k, row.p_finish_pct), xytext=(ox, 4.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=style.SMALL - 1.0, color=C_CLOSED, fontweight="bold")

    ax.annotate(
        "", xy=(3.0, exp.p_finish_pct + 6.5), xytext=(3.0, nl.p_finish_pct - 7.5),
        arrowprops=dict(arrowstyle="-|>", color=C_EXPL, lw=0.75, ls=":", shrinkA=0, shrinkB=0),
        zorder=4,
    )
    ax.plot([3.0], [exp.p_finish_pct], color=C_EXPL, marker="D", ms=style.MARKER + 0.1,
            mfc="white", mec=C_EXPL, mew=1.0, ls="none", zorder=6)
    ax.annotate(f"{exp.p_finish_pct:.0f}%", (3.0, exp.p_finish_pct), xytext=(-6, 1),
                textcoords="offset points", ha="right", va="center",
                fontsize=style.SMALL - 1.0, color=C_EXPL, fontweight="bold")

    ax.set_xlim(0.62, 4.30)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_ylim(-9, 113)
    ax.set_yticks([0, 25, 50, 75, 100])
    if not show_ylabel:
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("Action prob. $P(\\mathrm{Finish})$ (%)")
    ax.set_xlabel("Executed step $k$")
    ax.set_title(title, loc="center", fontsize=style.SMALL + 0.25, fontweight="normal", color=style.INK, pad=2.5)


def plot_depth_heatmap(ax, layers: pd.DataFrame) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, 11)
    row_specs = [
        ("qwen3.5-27b", "k3_closure", "27B  $k{=}3$", CMAP_27B),
        ("qwen3.5-27b", "k2_closure", "27B  $k{=}2$", CMAP_27B),
        ("qwen3-8b", "k3_closure", "8B   $k{=}3$", CMAP_8B),
        ("qwen3-8b", "k2_closure", "8B   $k{=}2$", CMAP_8B),
    ]
    bin_rows = []
    for r_idx, (mkey, setting, _, cmap) in enumerate(row_specs):
        y = len(row_specs) - 1 - r_idx
        sub = layers[(layers.model == mkey) & (layers.setting == setting)]
        for b in range(10):
            lo, hi = edges[b], edges[b + 1]
            mask = (sub["depth"] >= lo) & (sub["depth"] <= hi if b == 9 else sub["depth"] < hi)
            val = float(sub.loc[mask, "mean"].mean())
            bin_rows.append(dict(panel="layer_bin", model=mkey, setting=f"{setting}:bin{b}", mean=val))
            txt = "0.00" if abs(val) < 0.005 else f"{val:.2f}"
            draw_cell(ax, b, y, val, cmap, 0.0, 0.60, txt, fontsize=5.6, border_lw=1.0)
    ax.axhline(1.5, color="white", lw=2.2, zorder=4)
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f".{b}" if b > 0 else "0" for b in range(10)])
    ax.set_yticks([3, 2, 1, 0])
    ax.set_yticklabels([r[2] for r in row_specs], fontsize=style.SMALL - 0.2)
    ax.tick_params(axis="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Normalized depth bin $l/(L{-}1)$ (decile start)")
    return pd.DataFrame(bin_rows)


def plot_depth_polyline(ax, layers: pd.DataFrame) -> None:
    edges = np.linspace(0.0, 1.0, 11)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    ax.axhline(0, color=style.AXIS, lw=0.6, ls=(0, (2, 2)), zorder=1)
    style.hgrid(ax)
    band_cfg = {
        "qwen3.5-27b": ("27B\nL50–55", 0.14),
        "qwen3-8b": ("8B\nL21–26", 0.11),
    }
    for mkey, _ in MODELS:
        color, marker = MODEL_COLORS[mkey], MODEL_MARKERS[mkey]
        sub_k3 = layers[(layers.model == mkey) & (layers.setting == "k3_closure")].sort_values("layer")
        sub_k2 = layers[(layers.model == mkey) & (layers.setting == "k2_closure")].sort_values("layer")
        n_l = int(sub_k3["n_layers"].iloc[0])
        sel_l = int(sub_k3["selected_layer"].iloc[0])
        end_l = int(sub_k3["band_end"].iloc[0])
        x0, x1 = sel_l / (n_l - 1), end_l / (n_l - 1)
        btext, balpha = band_cfg[mkey]
        ax.axvspan(x0, x1, color=color, alpha=balpha, lw=0, zorder=0)
        ax.text((x0 + x1) / 2, 0.735, btext, ha="center", va="top", fontsize=style.SMALL - 1.1,
                linespacing=0.95, color=color)

        y_k3, y_k2 = [], []
        for b in range(10):
            lo, hi = edges[b], edges[b + 1]
            m3 = (sub_k3["depth"] >= lo) & (sub_k3["depth"] <= hi if b == 9 else sub_k3["depth"] < hi)
            m2 = (sub_k2["depth"] >= lo) & (sub_k2["depth"] <= hi if b == 9 else sub_k2["depth"] < hi)
            y_k3.append(float(sub_k3.loc[m3, "mean"].mean()))
            y_k2.append(float(sub_k2.loc[m2, "mean"].mean()))

        ax.plot(
            bin_centers, y_k2, color=color, lw=style.LINE - 0.15, ls="--", alpha=0.88,
            marker=marker, ms=style.MARKER - 0.8, mfc="white", mec=color, mew=0.75, zorder=2,
        )
        ax.plot(
            bin_centers, y_k3, color=color, lw=style.LINE + 0.1, ls="-",
            marker=marker, ms=style.MARKER - 0.15, mfc=color, mec="white", mew=0.35, zorder=3,
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0.0", "0.25", "0.50", "0.75", "1.0"])
    ax.set_ylim(-0.06, 0.76)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Normalized layer depth $l/(L{-}1)$")
    ax.set_ylabel("$\\Delta s(\\boldsymbol{h})$")
    line_handles = [
        Line2D([], [], color=style.INK, lw=style.LINE + 0.1, ls="-", marker="o",
               ms=style.MARKER - 0.6, mfc=style.INK, mec="white", mew=0.3, label="$k{=}3$"),
        Line2D([], [], color=style.INK, lw=style.LINE - 0.15, ls="--", marker="o",
               ms=style.MARKER - 0.85, mfc="white", mec=style.INK, mew=0.75, label="$k{=}2$"),
    ]
    ax.legend(handles=line_handles, loc="upper left", bbox_to_anchor=(0.0, 0.99),
              fontsize=style.SMALL - 0.5, handlelength=1.6, labelspacing=0.2)


def render(band_df: pd.DataFrame, layer_df: pd.DataFrame, out_pdf: Path, out_csv: Path | None = None) -> None:
    fig = plt.figure(figsize=(style.TEXT_WIDTH, 3.88))

    w = 0.200
    inner_gap = 0.020
    group_gap = 0.082
    w_pair = 2 * w + inner_gap  # 0.420

    x_a1 = 0.072
    x_a2 = x_a1 + w + inner_gap
    x_b1 = x_a2 + w + group_gap
    x_b2 = x_b1 + w + inner_gap

    # Row 1: controlled-step trajectories
    y1, h1 = 0.520, 0.338
    ax_a1 = fig.add_axes([x_a1, y1, w, h1])
    ax_a2 = fig.add_axes([x_a2, y1, w, h1])
    ax_b1 = fig.add_axes([x_b1, y1, w, h1])
    ax_b2 = fig.add_axes([x_b2, y1, w, h1])

    # Row 2: layer-wise depth profile (flush with Row 1 column edges)
    y2, h2 = 0.088, 0.268
    ax_c = fig.add_axes([x_a1, y2, w_pair, h2])
    ax_d = fig.add_axes([x_b1, y2, w_pair, h2])

    s27 = band_df[band_df.model == "qwen3.5-27b"]
    s8 = band_df[band_df.model == "qwen3-8b"]
    l27 = f"L{int(s27.layer_start.iloc[0])}–{int(s27.layer_end.iloc[0])}"
    l8 = f"L{int(s8.layer_start.iloc[0])}–{int(s8.layer_end.iloc[0])}"

    plot_shift_panel(ax_a1, s27, f"Qwen3.5-27B ({l27})", show_ylabel=True)
    plot_shift_panel(ax_a2, s8, f"Qwen3-8B ({l8})", show_ylabel=False)
    plot_prob_panel(ax_b1, s27, "Qwen3.5-27B", show_ylabel=True)
    plot_prob_panel(ax_b2, s8, "Qwen3-8B", show_ylabel=False)

    bin_df = plot_depth_heatmap(ax_c, layer_df)
    plot_depth_polyline(ax_d, layer_df)

    # Consistent Figure 3 bold sans-serif headers for all four panels
    x_left_mid = x_a1 + w_pair / 2
    x_right_mid = x_b1 + w_pair / 2
    fig.text(x_left_mid, 0.916, "(a) Matched-step completion shift",
             ha="center", va="bottom", fontfamily=SANS_FONT, fontsize=style.TITLE, fontweight="bold", color=style.INK)
    fig.text(x_right_mid, 0.916, "(b) Premature commit probability",
             ha="center", va="bottom", fontfamily=SANS_FONT, fontsize=style.TITLE, fontweight="bold", color=style.INK)
    fig.text(x_left_mid, 0.376, "(c) Layer-wise closure shift (binned)",
             ha="center", va="bottom", fontfamily=SANS_FONT, fontsize=style.TITLE, fontweight="bold", color=style.INK)
    fig.text(x_right_mid, 0.376, "(d) Depth-binned trajectory",
             ha="center", va="bottom", fontfamily=SANS_FONT, fontsize=style.TITLE, fontweight="bold", color=style.INK)

    handles = [
        Line2D([], [], color=C_FULL, marker="o", lw=style.LINE, ms=style.MARKER, label="Full chain (base)"),
        Line2D([], [], color=C_OPEN, marker="s", lw=style.LINE, ls="--", ms=style.MARKER, label="Open gap"),
        Line2D([], [], color=C_CLOSED, marker="^", lw=style.LINE + 0.15, ms=style.MARKER + 0.35, label="Closed gap"),
        Line2D([], [], color=C_EXPL, marker="D", mfc="white", mec=C_EXPL, mew=1.0, ls="none",
               ms=style.MARKER + 0.1, label="Explicit stages ($k{=}3$)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.522, 0.996), ncol=4, columnspacing=1.3)

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.015,
                metadata={"CreationDate": None, "Creator": "AvaBench figures/src"})
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        combined = pd.concat([band_df, layer_df, bin_df], ignore_index=True)
        combined.to_csv(out_csv, index=False)
    plt.close(fig)


def main() -> None:
    band_df, layer_df = load_data()
    render(band_df, layer_df, style.FIG_DIR / "fig_mechanism.pdf", style.DATA_DIR / "fig_mechanism.csv")
    print("wrote outputs/paper/figures/fig_mechanism.pdf (4 panels: a-b controlled steps, c-d layer depth) and outputs/paper/data/fig_mechanism.csv")
    for m, grp in band_df.groupby("model"):
        print(f"--- {m} (L{int(grp.layer_start.iloc[0])}-{int(grp.layer_end.iloc[0])}) ---")
        print(grp[["group", "label", "step_k", "delta_s_mean", "p_finish_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
