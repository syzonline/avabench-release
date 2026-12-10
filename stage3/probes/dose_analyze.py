"""Tables for probe_dose. Run from the repository root: PYTHONPATH=src:. python stage3/probes/dose_analyze.py <model>."""
import glob, json, math, statistics as st, sys
from collections import defaultdict
model = sys.argv[1]
root = f"outputs/stage3/{model}"
rows = [json.loads(l) for f in sorted(glob.glob(f"{root}/probe_dose/dose*.jsonl")) for l in open(f)]
fixed = [json.loads(l) for f in sorted(glob.glob(f"{root}/probe_matched/probe*.jsonl")) for l in open(f)]
rows += [dict(r, variant="fixed_" + r["variant"]) for r in fixed if r["variant"] in ("a1", "a2")]
def lse(v):
    v = [x for x in v if x is not None and not math.isinf(x)]; m = max(v); return m + math.log(sum(math.exp(x - m) for x in v))
def logit_fin(r):
    s = r["action_logprobs"]; return s["harness_finish"] - lse([v for k, v in s.items() if k != "harness_finish"])
for r in rows:
    r["_lf"] = logit_fin(r); r["_tool"] = r.get("log_p_tool", lse(r["action_logprobs"].values()))
by = defaultdict(dict)
for r in rows: by[(r["suite"], r["label"])][(r["context_id"], r["variant"])] = r
order = ["none"] + [f"{w}_x{c}" for w in ("done", "prog", "rand0") for c in (1, 2, 4, 8)] + ["fixed_a1", "fixed_a2"]
print(f"== {model}: {len(rows)} rows")
def table(title, fn, fmt):
    print(f"\n{title}")
    print(f"{'label':24}" + "".join(f"{v:>10}" for v in order))
    for key, g in sorted(by.items()):
        cells = []
        for v in order:
            vals = [fn(g[(c, v)], g[(c, "none")]) for c, vv in g if vv == v and (c, "none") in g]
            cells.append(f"{fmt(vals):>10}" if vals else f"{'-':>10}")
        print(f"{key[0][:4] + ' ' + key[1]:24}" + "".join(cells))
table("median d logit P(finish) vs none", lambda r, n: r["_lf"] - n["_lf"], lambda v: f"{st.median(v):+.1f}")
table("median d log P(control) vs none", lambda r, n: r["log_p_control"] - n["log_p_control"], lambda v: f"{st.median(v):+.1f}")
table("mean P(finish)", lambda r, n: r["p_finish"], lambda v: f"{st.mean(v):.3f}")
table("share of contexts with P(finish) > 0.5", lambda r, n: r["p_finish"] > 0.5, lambda v: f"{sum(v)}/{len(v)}")
table("median d log P(any scored tool call) vs none (format check)", lambda r, n: r["_tool"] - n["_tool"], lambda v: f"{st.median(v):+.2f}")
table("mean P(unavailable|control)", lambda r, n: r["p_unavailable_given_control"], lambda v: f"{st.mean(v):.2f}")
