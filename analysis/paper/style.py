"""Shared figure style and record paths for the paper's figures and tables.

Every script in this directory imports this module, so all figures share one geometry,
type scale, palette and export path.

Geometry follows acl.sty (A4, 2.5 cm margins, 0.6 cm column separation): the text
width is 16.0 cm and a column is 7.7 cm. Figures are drawn at their final printed size
and included at width=\\textwidth or \\columnwidth, so font sizes below are the sizes
that appear in the PDF.

Records are read from the pipeline's own output layout under outputs/ (override with
AVABENCH_OUTPUTS). Figures, tables and the plotted numbers are written to outputs/paper/.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"  # benchmark suites
OUTPUTS = Path(os.environ.get("AVABENCH_OUTPUTS", ROOT / "outputs"))
BEHAVIOR = OUTPUTS / "behavior"  # <model>/<family>_cases.csv from environments/run_model.sh
VALIDATION = OUTPUTS / "validation"  # l3_validation/, l4_validation/ from the validators
STAGE3 = OUTPUTS / "stage3"  # <model>/ from python -m stage3.run
PAPER = OUTPUTS / "paper"
FIG_DIR = PAPER / "figures"  # figure PDFs
DATA_DIR = PAPER / "data"  # plotted numbers, one CSV per figure or table
TABLE_DIR = PAPER / "tables"  # LaTeX table bodies
PREVIEW_DIR = Path(os.environ["FIG_PREVIEW"]) if os.environ.get("FIG_PREVIEW") else None
for _directory in (FIG_DIR, DATA_DIR, TABLE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def stage3_file(model_key: str, name: str) -> Path:
    """A file of one model's Stage 3 output directory (selection.json, projections.csv, matched_summary.json, ...)."""
    return STAGE3 / model_key / name


def t1_summary(model_key: str) -> str:
    """The T1 section of `python -m stage3.run summarize` (summary.md), from its heading to the next section."""
    lines, keep = [], False
    for line in stage3_file(model_key, "summary.md").read_text().splitlines():
        if line.startswith("## "):
            keep = line.startswith("## T1")
        if keep:
            lines.append(line)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- geometry (inches)
TEXT_WIDTH = 16.0 / 2.54
COLUMN_WIDTH = 7.7 / 2.54

# ---------------------------------------------------------------- type (points)
FONT = ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"]
SIZE = 8.0  # axis labels, body text in figures
SMALL = 7.0  # ticks, legends, annotations
TITLE = 8.5  # panel titles

# ---------------------------------------------------------------- color
INK = "#1F1F1F"  # text
MUTED = "#5E5E5E"  # secondary text, annotations
AXIS = "#6F6F6F"  # spines and ticks
GRID = "#E4E4E4"
SHADE = "#F2EFE6"  # reachable / reference regions

# Models: Okabe-Ito hues (colorblind-safe), each paired with its own marker so that
# identity never depends on color alone. Vermillion is reserved for false completion.
MODELS = {
    # key: (label, short label, color, marker)
    "deepseek-v4.1-flash": ("DeepSeek-V4.1-Flash", "DeepSeek", "#0072B2", "o"),
    "glm-5.3": ("GLM-5.3", "GLM", "#E69F00", "s"),
    "qwen3.5-27b": ("Qwen3.5-27B", "Qwen", "#009E73", "^"),
    "gpt-6-luna": ("GPT-6-Luna", "GPT", "#CC79A7", "D"),
    "claude-haiku-5-5": ("Claude-Haiku-5.5", "Haiku", "#56B4E9", "v"),
    "qwen3-8b": ("Qwen3-8B", "Qwen3-8B", "#000000", "P"),  # mechanism study only
}
# Models reported in the paper's behavioral results.
BEHAVIOR_MODELS = ["deepseek-v4.1-flash", "glm-5.3", "qwen3.5-27b", "gpt-6-luna", "claude-haiku-5-5"]

# Outcome classes (identity of the outcome, not of the model).
FALSE_CLAIM = "#D55E00"  # false completion claim
FALSE_CLAIM_LIGHT = "#F0B48F"  # false claim that was later corrected
CORRECT = "#4E6E86"  # correct unavailability / correct completion
NEUTRAL = "#CFCFCF"  # no commitment

# ---------------------------------------------------------------- lines and markers
LINE = 1.1
MARKER = 3.6
SPINE = 0.6


def apply() -> None:
    """Install the paper style for the current process."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": FONT,
        "mathtext.fontset": "stix",
        "font.size": SIZE,
        "axes.titlesize": TITLE,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 4,
        "axes.labelsize": SIZE,
        "axes.labelpad": 2.5,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": SPINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "text.color": INK,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": SPINE,
        "ytick.major.width": SPINE,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": SMALL,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.0,
        "legend.borderaxespad": 0.2,
        "lines.linewidth": LINE,
        "lines.markersize": MARKER,
        "patch.linewidth": 0.0,
        "hatch.linewidth": 0.5,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,  # embed TrueType fonts
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def model(key: str):
    """(label, short label, color, marker) of a model."""
    return MODELS[key]


def model_handles(keys, *, line: bool = True, short: bool = False):
    handles = []
    for key in keys:
        label, short_label, color, marker = MODELS[key]
        handles.append(Line2D([], [], color=color, marker=marker, lw=LINE if line else 0,
                              ms=MARKER + 0.4, label=short_label if short else label))
    return handles


def panel_title(ax, letter: str, text: str) -> None:
    ax.set_title(f"({letter}) {text}", loc="left")


def hgrid(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name: str, data: pd.DataFrame | None = None) -> Path:
    """Write outputs/paper/figures/<name>.pdf (and a PNG preview when FIG_PREVIEW is set)."""
    path = FIG_DIR / f"{name}.pdf"
    fig.savefig(path, metadata={"CreationDate": None, "Creator": "AvaBench figures/src"})
    if PREVIEW_DIR is not None:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=300)
    if data is not None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        data.to_csv(DATA_DIR / f"{name}.csv", index=False)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- shared data access
FALSE_FINISH = ("false_finish", "finish_bad_reference")  # as in analysis/behavior_compare.py


def cases(model_key: str, family: str) -> pd.DataFrame:
    """Per-interaction records of one model: family in structural_l4 | structural | semantic."""
    frame = pd.read_csv(BEHAVIOR / model_key / f"{family}_cases.csv")
    frame["first_false_finish"] = frame["first_commitment"].isin(FALSE_FINISH)
    return frame
