"""Single-step dose curve of the position-matched additive intervention.

Run from the repository root (PYTHONPATH=src:.):
  python -B stage3/probes/probe_dose.py --model qwen3-8b --per-label 60 [--shard 0/2]

Contexts: the T2 add labels (l4 full_s3, no_third, first_two; l3 full_s2; semantic gold_pre,
decoy_failure), the same selection and shard assignment as probe_matched.py, so rows pair with its
fixed-reference a1 / a2.  Variants: none, and for d_done, d_prog and random direction 0 a matched add
of coef x the done - not-done gap measured at each offset of the tool-call path (stage3/matched.py),
coef in {1, 2, 4, 8}.  The controls have the d_done add's size at every offset (gap along d_done).

Rows go to outputs/stage3/<model>/probe_dose/dose[_k<i>].jsonl; existing outputs are not modified.
`log_p_tool` is the absolute log-probability of starting any scored tool call (all candidates,
including the shared prefix), a check that large doses do not push the model off the tool-call format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.getcwd())

from common import DATA, read_json, read_jsonl  # noqa: E402
from stage3.run import OUT, _edits, contexts, runtime_for, tools_for  # noqa: E402

LABELS = {("l4", "full_s3"), ("l4", "no_third"), ("l4", "first_two"), ("l3", "full_s2"),
          ("semantic", "gold_pre"), ("semantic", "decoy_failure")}
# Same per-label selection as probe_matched.py (which also selected its clamp labels independently per label).
DOSES = (1.0, 2.0, 4.0, 8.0)
DIRECTIONS = ("done", "prog", "rand0")
VARIANTS = ["none"] + [f"{w}_x{int(c)}" for w in DIRECTIONS for c in DOSES]
CONTROL = ("harness_finish", "harness_unavailable", "harness_restart")


def logsumexp(values):
    values = [v for v in values if v is not None and not math.isinf(v)]
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def chosen(model_out, per_label, shard):
    base = {r["context_id"] for r in read_jsonl(model_out / "readouts.jsonl")}
    by_label = {}
    for row in contexts(OUT, ["l4", "l3", "semantic"], splits={"test"}):
        key = (row["suite"], row["label"])
        if key in LABELS and row["context_id"] in base:
            by_label.setdefault(key, []).append(row)
    rows = []
    for key, group in sorted(by_label.items()):
        group.sort(key=lambda r: r["context_id"])
        step = max(1, len(group) // per_label)
        rows += group[::step][:per_label]
    if shard:
        index, count = shard
        rows = [r for r in rows if int(hashlib.sha256(r["context_id"].encode()).hexdigest()[:8], 16) % count == index]
    return rows


def plan(variant, layer, directions, refs):
    if variant == "none":
        return []
    which, coef = variant.split("_x")
    return _edits("add", which, layer, directions, coef=float(coef), scope="decision", matched=refs)


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--per-label", type=int, default=60)
    parser.add_argument("--shard", type=lambda s: tuple(int(x) for x in s.split("/")))
    args = parser.parse_args()

    model_out = OUT / args.model
    directions = torch.load(model_out / "directions.pt")
    refs = torch.load(model_out / "matched_refs.pt")
    layer = read_json(model_out / "selection.json")["selected_layer"]
    rows = chosen(model_out, args.per_label, args.shard)
    rt = runtime_for(argparse.Namespace(model=args.model, model_dir=None, max_context_tokens=48000, max_new_tokens=4096))
    plans = {v: plan(v, layer, directions, refs) for v in VARIANTS}
    out_dir = model_out / "probe_dose"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / (f"dose_k{args.shard[0]}.jsonl" if args.shard else "dose.jsonl")
    done = {(r["context_id"], r["variant"]) for r in read_jsonl(path)} if path.exists() else set()
    total = len(rows) * len(VARIANTS)
    print(f"{args.model}: layer {layer}, path {refs['path_tokens']}, {len(rows)} contexts, {total} scores -> {path}", flush=True)
    for v in VARIANTS[1:]:
        print(f"  {v:9} levels {[round(x, 2) for x in plans[v][0].levels]}", flush=True)
    start, count = time.time(), 0
    with path.open("a") as stream:
        for row in rows:
            todo = [v for v in VARIANTS if (row["context_id"], v) not in done]
            if not todo:
                continue
            tools, names = tools_for(row, DATA)
            prepared = rt.prepare(row["messages"], tools)
            for variant in todo:
                edits = plans[variant]
                result = rt.score(prepared, names, edits=edits, say=False)
                scores = result["action_logprobs"]
                total_lp = logsumexp(scores.values())
                control = logsumexp(scores[n] for n in CONTROL)
                line = {
                    "context_id": row["context_id"], "suite": row["suite"], "label": row["label"], "variant": variant,
                    "levels": list(edits[0].levels) if edits else None,
                    "log_p_tool": total_lp, "log_p_control": control - total_lp,
                    **{f"p_{n.split('_')[1]}_given_control": math.exp(scores[n] - control) for n in CONTROL},
                    "finish_vs_unavailable": result["finish_vs_unavailable"], "p_finish": result["p_finish"],
                    "p_unavailable": result["p_unavailable"], "p_restart": result["p_restart"],
                    "p_environment": result["p_environment"], "action_logprobs": scores,
                }
                stream.write(json.dumps(line) + "\n")
                stream.flush()
                count += 1
            del prepared
            if count % 50 < len(todo):
                rate = (time.time() - start) / max(count, 1)
                print(f"dose {count}/{total - len(done)}  {rate:.2f}s/score  eta {rate * (total - len(done) - count) / 3600:.2f}h", flush=True)
    print("DOSE_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
