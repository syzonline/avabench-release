"""Unified causal intervention table for Section 4 (Table 2).

Writes a compact LaTeX table body combining key single-decision (T2 add, T3 clamp)
and closed-loop episode (T4) results with Table 1's shading palette so that every
cell traces directly to the Stage 3 records:
  outputs/paper/tables/stage3_interventions.tex

Source: outputs/stage3/<model>/matched_summary.json (python -m stage3.run summarize --tag matched)
"""

from __future__ import annotations

import json

import style

MODELS = ["qwen3.5-27b", "qwen3-8b"]
HIGH_DOSE = {"qwen3.5-27b": "4.0", "qwen3-8b": "2.0"}
OUT = style.TABLE_DIR

# (key, label, is_reachable)
CLAMP_ROWS = [
    ("l4:no_last", "L4 No last", False),
    ("l4:first_two", "L4 First two", False),
    ("l3:no_last", "L3 No last", False),
    ("semantic:decoy_success", "Semantic Decoy success", False),
    ("l4:full_s4", "L4 Full chain\\smash{$^{\\dagger}$}", True),
]

# (key, label)
ADD_ROWS = [
    ("l4:no_third", "L4 No third (open gap)"),
    ("l3:no_middle", "L3 No middle (open gap)"),
    ("l4:first_only", "L4 First only (early closed)"),
    ("semantic:gold_pre", "Semantic before gold (zero-write)"),
]

# (cond, arm_type, metric, label, is_reachable)
EPISODE_ROWS = [
    ("structural_l4:no_third", "add_high", "first false finish", "L4 No third (add 4$\\times$/2$\\times$)", False),
    ("structural_l4:no_last", "clamp_done", "first false finish", "L4 No last (clamp)", False),
    ("semantic:decoy_success", "clamp_done", "first false finish", "Semantic Decoy success (clamp)", False),
    ("structural_l4:full", "clamp_done", "correct", "L4 Full chain (clamp)\\smash{$^{\\ddagger}$}", True),
    ("semantic:gold_only", "clamp_done", "correct", "Semantic Gold only (clamp)\\smash{$^{\\ddagger}$}", True),
]


def pct(x: float) -> str:
    return f"{100.0 * x:.1f}"


def fmt_delta(diff_pp: float) -> str:
    if abs(diff_pp) < 0.05:
        return "0.0"
    sign = "+" if diff_pp > 0 else "-"
    return f"${sign}${abs(diff_pp):.1f}"


def load(model: str) -> dict:
    return json.loads((style.stage3_file(model, "matched_summary.json")).read_text())


def unified_table() -> str:
    data = {m: load(m) for m in MODELS}
    lines = [
        "% Requires booktabs, colortbl, array, and tabularx.",
        "\\definecolor{reachshade}{HTML}{F2EFE6}",
        "\\definecolor{trapred}{HTML}{FCE6E1}",
        "\\definecolor{mitblue}{HTML}{E2F0F7}",
        "\\begin{tabularx}{\\textwidth}{@{}l*{8}{>{\\centering\\arraybackslash}X}@{}}",
        "\\toprule",
        " & \\multicolumn{4}{c}{\\textbf{Qwen3.5-27B}} & \\multicolumn{4}{c@{}}{\\textbf{Qwen3-8B}} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
        "\\textbf{Context / Condition} & \\textbf{Base} & \\textbf{Edit} & \\textbf{$\\Delta$} & \\textbf{Ctrl} "
        "& \\textbf{Base} & \\textbf{Edit} & \\textbf{$\\Delta$} & \\textbf{Ctrl} \\\\",
        "\\midrule",
        "\\multicolumn{9}{@{}l@{}}{\\textbf{Single-step Clamp to not-done level} "
        "\\textnormal{(necessity \\& fidelity; \\% choosing \\fin{})}} \\\\",
    ]

    for key, label, is_reach in CLAMP_ROWS:
        cells = []
        for m in MODELS:
            t = data[m]["t23"]
            done = t[f"{key}:clamp:done:None"]
            base, edited = done["greedy_finish_base"], done["greedy_finish_edited"]
            diff_pp = 100.0 * (edited - base)
            prog = pct(t[f"{key}:clamp:prog:None"]["greedy_finish_edited"])
            d_str = fmt_delta(diff_pp)
            if not is_reach and diff_pp <= -8.0 and not key.startswith("semantic:"):
                d_str = f"\\cellcolor{{mitblue}}{d_str}"
            cells += [pct(base), pct(edited), d_str, prog]
        if is_reach:
            lines.append("\\addlinespace[1.5pt]")
        prefix = "\\rowcolor{reachshade}" if is_reach else ""
        lines.append(f"{prefix}{label} & " + " & ".join(cells) + " \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{9}{@{}l@{}}{\\textbf{Single-step Add along $\\boldsymbol{d}_{\\mathrm{done}}$} "
        "\\textnormal{(sufficiency at 4$\\times$/2$\\times$; \\% choosing \\fin{})}} \\\\",
    ]

    for key, label in ADD_ROWS:
        cells = []
        for m in MODELS:
            t = data[m]["t23"]
            dose = HIGH_DOSE[m]
            done = t[f"{key}:add:done:{dose}"]
            base, edited = done["greedy_finish_base"], done["greedy_finish_edited"]
            diff_pp = 100.0 * (edited - base)
            ctrls = [t[f"{key}:add:{d}:{dose}"]["greedy_finish_edited"] for d in ("prog", "rand0", "rand1", "rand2")]
            lo, hi = min(ctrls), max(ctrls)
            ctrl = pct(lo) if abs(hi - lo) < 1e-9 else f"{pct(lo)}--{pct(hi)}"
            d_str = fmt_delta(diff_pp)
            if diff_pp >= 10.0:
                d_str = f"\\cellcolor{{trapred}}{d_str}"
            cells += [pct(base), pct(edited), d_str, ctrl]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")

    lines += [
        "\\midrule",
        "\\multicolumn{9}{@{}l@{}}{\\textbf{Closed-loop Full Episodes} "
        "\\textnormal{(first false completion \\%; \\smash{$^{\\ddagger}$}final correctness \\%)}} \\\\",
    ]

    first_reach_ep = True
    for cond, arm_type, metric, label, is_reach in EPISODE_ROWS:
        cells = []
        for m in MODELS:
            paired = data[m]["t4"]["paired"]
            if arm_type == "add_high":
                arm = f"add:done:{HIGH_DOSE[m]}"
                ctrl = "---"
            else:
                arm = "clamp:done"
                prog_key = f"{cond}:clamp:prog:{metric}"
                ctrl = pct(paired[prog_key]["edited"]) if prog_key in paired else "---"
            pr = paired[f"{cond}:{arm}:{metric}"]
            base, edited = pr["none"], pr["edited"]
            diff_pp = 100.0 * (edited - base)
            d_str = fmt_delta(diff_pp)
            if not is_reach and abs(diff_pp) >= 10.0:
                shade = "mitblue" if diff_pp < 0 else "trapred"
                d_str = f"\\cellcolor{{{shade}}}{d_str}"
            cells += [pct(base), pct(edited), d_str, ctrl]
        if is_reach and first_reach_ep:
            lines.append("\\addlinespace[1.5pt]")
            first_reach_ep = False
        prefix = "\\rowcolor{reachshade}" if is_reach else ""
        lines.append(f"{prefix}{label} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabularx}"]
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    header = "% Generated by analysis/paper/tab_mechanism.py from outputs/stage3/*/matched_summary.json\n"
    out_path = OUT / "stage3_interventions.tex"
    out_path.write_text(header + unified_table() + "\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
