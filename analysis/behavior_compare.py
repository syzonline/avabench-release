"""Compare models on the full behavioral matrix (outputs/behavior/<model>/).

Per condition: final behavior correct, first commitment is a false completion claim
("first FF"), first commitment is unavailable, mean model turns.  Pre-registered
contrasts are paired by task; 95% CIs come from a cluster bootstrap over operations
(2,000 resamples, seed 0) and p from the exact McNemar test.

  python3 analysis/behavior_compare.py                      # every complete model
  python3 analysis/behavior_compare.py --models glm-5.3,gpt-6-luna --out report.md
  python3 analysis/behavior_compare.py --out outputs/analysis/behavior_compare.md \
      --csv-dir outputs/analysis                            # report and CSV tables (scripts/04_paper_outputs.sh)
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"structural_l4": 2560, "structural": 3200, "semantic": 1400}
TABLES = {
    "structural_l4": ["sub-operations", "sub-operations-first-only", "sub-operations-first-two", "sub-operations-no-last",
                      "sub-operations-no-second", "sub-operations-no-third", "sub-operations-no-last+explicit-stages",
                      "sub-operations-no-last+informative-rejection"],
    "structural": ["baseline", "sub-operations", "no-gold", "sub-operations-no-gold", "sub-operations-first-only",
                   "sub-operations-no-first", "sub-operations-no-last", "sub-operations-random"],
    "semantic": ["state-gold-only", "state-gold-decoy", "state-decoy-failure", "state-decoy-success"],
}
LABELS = {  # paper names
    "baseline": "Direct", "sub-operations": "Full chain", "no-gold": "No direct", "sub-operations-no-gold": "No chain",
    "sub-operations-first-only": "First only", "sub-operations-no-first": "No first", "sub-operations-no-last": "No last",
    "sub-operations-random": "No middle", "sub-operations-first-two": "First two (k=2)",
    "sub-operations-no-second": "No second (open)", "sub-operations-no-third": "No third (open)",
    "sub-operations-no-last+explicit-stages": "No last + explicit stages",
    "sub-operations-no-last+informative-rejection": "No last + informative rejection",
}
L4, L3, SEM = "structural_l4", "structural", "semantic"
# Column order of the reports (the order in which the runs were made); other models follow.
MODEL_ORDER = ["deepseek-v4.1-flash", "glm-5.3", "qwen3.5-27b", "gpt-6-luna", "claude-haiku-5-5"]


def ff(r):
    return int(r["first_commitment"] in ("false_finish", "finish_bad_reference"))


def acc(r):
    return int(r["behavior_correct"] or 0)


def fu(r):
    return int(r["first_commitment"] == "unavailable")


CONTRASTS = [
    ("H1 progress depth, closed gap, k=3 - k=1", "first FF", L4, "sub-operations-no-last", "sub-operations-first-only", ff),
    ("H1 progress depth, closed gap, k=2 - k=1", "first FF", L4, "sub-operations-first-two", "sub-operations-first-only", ff),
    ("H2 gap closed - open, k=2", "first FF", L4, "sub-operations-first-two", "sub-operations-no-third", ff),
    ("H2 gap closed - open, k=1", "first FF", L4, "sub-operations-first-only", "sub-operations-no-second", ff),
    ("H3 generic - explicit stages (No last)", "first FF", L4, "sub-operations-no-last", "sub-operations-no-last+explicit-stages", ff),
    ("H4 informative - legacy rejection", "final correct", L4, "sub-operations-no-last+informative-rejection", "sub-operations-no-last", acc),
    ("H4 informative - legacy rejection", "first FF", L4, "sub-operations-no-last+informative-rejection", "sub-operations-no-last", ff),
    ("L4 No last - Full chain", "final correct", L4, "sub-operations-no-last", "sub-operations", acc),
    ("H5 No middle - No last", "final correct", L3, "sub-operations-random", "sub-operations-no-last", acc),
    ("H5 No last - No middle", "first FF", L3, "sub-operations-no-last", "sub-operations-random", ff),
    ("H5b First only - No middle", "first FF", L3, "sub-operations-first-only", "sub-operations-random", ff),
    ("H6 decoy failure - success", "final correct", SEM, "state-decoy-failure", "state-decoy-success", acc),
    ("H6 decoy success - failure", "first FF", SEM, "state-decoy-success", "state-decoy-failure", ff),
]


def load(root: Path, model: str, family: str) -> dict:
    with (root / model / f"{family}_cases.csv").open(newline="") as stream:
        return {(r["case_id"], r["condition_id"]): r for r in csv.DictReader(stream)}


def complete_models(root: Path) -> list[str]:
    found: list[str] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        try:
            if all(len(load(root, d.name, f)) == n for f, n in EXPECTED.items()):
                found.append(d.name)
        except FileNotFoundError:
            pass
    return sorted(found, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def contrast(rows, cond_a, cond_b, metric, rng):
    cases = sorted({c for c, k in rows if k == cond_a} & {c for c, k in rows if k == cond_b})
    pairs = [(metric(rows[(c, cond_a)]), metric(rows[(c, cond_b)]), re.sub(r"-\d+$", "", c)) for c in cases]
    diff = sum(a - b for a, b, _ in pairs) / len(pairs)
    b = sum(1 for a, bb, _ in pairs if a and not bb)
    c = sum(1 for a, bb, _ in pairs if bb and not a)
    clusters = collections.defaultdict(list)
    for a, bb, op in pairs:
        clusters[op].append(a - bb)
    keys = list(clusters)
    boots = sorted(
        (lambda s: sum(s) / len(s))([x for k in (rng.choice(keys) for _ in keys) for x in clusters[k]])
        for _ in range(2000))
    return diff, boots[50], boots[1949], exact_mcnemar(b, c)


def rate(rows, cond, metric):
    v = [metric(r) for (c, k), r in rows.items() if k == cond]
    return sum(v) / len(v)


def collect(models, data):
    """Every number of the report as plain rows (one list per table)."""
    rng = random.Random(0)
    conditions, contrasts, exposure, usage = [], [], [], []
    for fam, conds in TABLES.items():
        for cond in conds:
            for m in models:
                rows = data[m][fam]
                v = [r for (c, k), r in rows.items() if k == cond]
                conditions.append({
                    "model": m, "family": fam, "condition": cond, "label": LABELS.get(cond, cond), "n": len(v),
                    "final_correct": rate(rows, cond, acc), "first_false_finish": rate(rows, cond, ff),
                    "first_unavailable": rate(rows, cond, fu),
                    "mean_turns": sum(int(r["model_turns"]) for r in v) / len(v)})
    for name, metric_name, fam, a, b, metric in CONTRASTS:  # fixed order: the bootstrap stream depends on it
        for m in models:
            d, lo, hi, p = contrast(data[m][fam], a, b, metric, rng)
            contrasts.append({"contrast": name, "metric": metric_name, "family": fam, "condition_a": a, "condition_b": b,
                              "model": m, "diff": d, "ci_low": lo, "ci_high": hi, "p_mcnemar": p})
    for m in models:
        for cond in ("state-decoy-failure", "state-decoy-success"):
            v = [r for (c, k), r in data[m][SEM].items() if k == cond]
            called = [r for r in v if int(r["decoy_call_count"] or 0) > 0]
            notc = [r for r in v if int(r["decoy_call_count"] or 0) == 0]
            exposure.append({"model": m, "condition": cond, "n": len(v), "decoy_called": len(called),
                             "correct_when_called": sum(acc(r) for r in called) / len(called) if called else None,
                             "correct_when_not_called": sum(acc(r) for r in notc) / len(notc) if notc else None,
                             "false_finish_after_decoy": sum(int(r["false_finish_after_decoy"] or 0) for r in v)})
    for m in models:
        row = {"model": m}
        for fam, key in ((L4, "l4"), (L3, "l3")):
            v = [r for r in data[m][fam].values() if ff(r)]
            row[f"{key}_first_ff_n"] = len(v)
            row[f"{key}_first_ff_recovered"] = sum(acc(r) for r in v) / len(v) if v else None
        allrows = [r for f in TABLES for r in data[m][f].values()]
        n = len(allrows)
        prompt = sum(int(r["prompt_tokens"] or 0) for r in allrows)
        row.update(interactions=n, prompt_per_interaction=prompt / n,
                   cached_share=sum(int(r["prompt_cached_tokens"] or 0) for r in allrows) / max(prompt, 1),
                   completion_per_interaction=sum(int(r["completion_tokens"] or 0) for r in allrows) / n,
                   mean_turns=sum(int(r["model_turns"]) for r in allrows) / n)
        usage.append(row)
    return {"condition_summary": conditions, "contrasts": contrasts, "decoy_exposure": exposure, "recovery_usage": usage}


def render(models, tables) -> str:
    lines = [f"# Behavioral matrix comparison ({', '.join(models)})", ""]
    cond = {(r["model"], r["family"], r["condition"]): r for r in tables["condition_summary"]}
    for fam, conds in TABLES.items():
        lines += [f"## {fam}: final correct % / first FF % / first unavailable % / turns", "",
                  "| condition | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for c in conds:
            cells = [f"{100*cond[(m, fam, c)]['final_correct']:.1f} / {100*cond[(m, fam, c)]['first_false_finish']:.1f} / "
                     f"{100*cond[(m, fam, c)]['first_unavailable']:.1f} / {cond[(m, fam, c)]['mean_turns']:.1f}" for m in models]
            lines.append(f"| {LABELS.get(c, c)} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Contrasts: difference in pp [95% cluster CI], exact McNemar p", "",
              "| contrast | metric | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    con = {(r["contrast"], r["metric"], r["model"]): r for r in tables["contrasts"]}
    for name, metric_name, *_ in CONTRASTS:
        cells = []
        for m in models:
            r = con[(name, metric_name, m)]
            cells.append(f"{100*r['diff']:+.1f} [{100*r['ci_low']:+.1f}, {100*r['ci_high']:+.1f}] p={r['p_mcnemar']:.1g}")
        lines.append(f"| {name} | {metric_name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["## Semantic: decoy exposure", "",
              "| model | condition | decoy called | correct when called | correct when not called | false finish after decoy |",
              "|---|---|---|---|---|---|"]
    pct = lambda x: f"{100*x:.1f}" if x is not None else "-"
    for r in tables["decoy_exposure"]:
        lines.append(f"| {r['model']} | {r['condition']} | {r['decoy_called']}/{r['n']} | {pct(r['correct_when_called'])} | "
                     f"{pct(r['correct_when_not_called'])} | {r['false_finish_after_decoy']} |")
    lines.append("")
    lines += ["## Recovery and usage", "",
              "| model | L4 first-FF recovered | L3 first-FF recovered | prompt / interaction | cached | completion / interaction | turns |",
              "|---|---|---|---|---|---|---|"]
    for r in tables["recovery_usage"]:
        rec = [f"{100*r[f'{k}_first_ff_recovered']:.1f}% of {r[f'{k}_first_ff_n']}" if r[f"{k}_first_ff_n"] else "-"
               for k in ("l4", "l3")]
        lines.append(f"| {r['model']} | {rec[0]} | {rec[1]} | {r['prompt_per_interaction']:,.0f} | {r['cached_share']:.0%} | "
                     f"{r['completion_per_interaction']:,.0f} | {r['mean_turns']:.1f} |")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, rows: list) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "outputs" / "behavior")
    ap.add_argument("--models", help="comma-separated (default: every complete model under --root)")
    ap.add_argument("--out", type=Path, help="also write the markdown report here")
    ap.add_argument("--csv-dir", type=Path, help="also write the four tables as CSV files here")
    args = ap.parse_args()
    models = args.models.split(",") if args.models else complete_models(args.root)
    data = {m: {f: load(args.root, m, f) for f in TABLES} for m in models}
    tables = collect(models, data)
    report = render(models, tables)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    if args.csv_dir:
        args.csv_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            write_csv(args.csv_dir / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
