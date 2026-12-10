"""Tables for probe_local.py. Run from the repository root: PYTHONPATH=src:. python stage3/probes/probe_local_analyze.py <model>."""
import json
import math
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from stage3.summary import _greedy_finish, mcnemar_exact  # noqa: E402

model = sys.argv[1]
root = f"outputs/stage3/{model}"
rows = [json.loads(l) for l in open(f"{root}/probe_local/probe.jsonl")]
by = defaultdict(dict)
for r in rows:
    by[(r["suite"], r["label"])].setdefault(r["variant"], {})[r["context_id"]] = r
order = ["none", "c6_m", "loc", "randm0", "randm1"]
print(f"== {model}: {len(rows)} rows")
print("cols: n | greedy finish base -> edited (lost/gained, McNemar p) | mean d f-u | P(finish) | P(env) | P(call) | "
      "mean |edit| offsets 0..6 | first-layer delta 0..6")
for label in sorted(by):
    base = by[label].get("none", {})
    print(f"-- {label[0]} {label[1]}")
    for v in order:
        g = by[label].get(v)
        if not g:
            continue
        ids = [c for c in g if c in base]
        gb = [_greedy_finish(base[c]) for c in ids]
        ge = [_greedy_finish(g[c]) for c in ids]
        lost = sum(b and not e for b, e in zip(gb, ge))
        gained = sum(e and not b for b, e in zip(gb, ge))
        dfu = st.mean(g[c]["finish_vs_unavailable"] - base[c]["finish_vs_unavailable"] for c in ids)
        line = (f"   {v:7} n={len(ids):3} gf {100 * sum(gb) / len(ids):5.1f} -> {100 * sum(ge) / len(ids):5.1f} "
                f"({lost}/{gained}, p={mcnemar_exact(lost, gained):.2g})  d f-u {dfu:+5.2f}  "
                f"P(fin) {st.mean(g[c]['p_finish'] for c in ids):.3f}  P(env) {st.mean(g[c]['p_environment'] for c in ids):.3f}  "
                f"P(call) {st.mean(math.exp(g[c]['log_p_tool']) for c in ids):.2f}")
        edits = [g[c].get("edit_abs_by_offset") for c in ids if g[c].get("edit_abs_by_offset")]
        if edits:
            keys = sorted({int(k) for e in edits for k in e})
            line += "  |edit| " + str([round(st.mean(e[str(k)] for e in edits if str(k) in e), 1) for k in keys])
        firsts = [g[c].get("first_layer_delta_by_offset") for c in ids if g[c].get("first_layer_delta_by_offset")]
        if firsts:
            keys = sorted({int(k) for e in firsts for k in e})
            line += "  first " + str([round(st.mean(e[str(k)] for e in firsts if str(k) in e), 1) for k in keys])
        errors = [g[c]["max_target_error"] for c in ids if g[c].get("max_target_error") is not None]
        if errors:
            line += f"  max target err {max(errors):.3f}"
        print(line)
# Reproduction against probe_matched (same contexts).
prev = defaultdict(dict)
for l in open(f"{root}/probe_matched/probe.jsonl"):
    r = json.loads(l)
    prev[r["variant"]][r["context_id"]] = r
for v in ("none", "c6_m"):
    diffs = [abs(r["finish_vs_unavailable"] - prev[v][r["context_id"]]["finish_vs_unavailable"])
             for r in rows if r["variant"] == v and r["context_id"] in prev[v]]
    if diffs:
        print(f"reproduce {v:5}: n={len(diffs)} |d f-u| mean {st.mean(diffs):.3f} max {max(diffs):.3f}")
