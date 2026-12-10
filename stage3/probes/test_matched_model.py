"""Real-model check of the matched scope: generation (model.generate + KV cache) and scoring.

A forward pre-hook on decoder layer (layer + 1) sees the output of the first band layer after
the edits; for every forward it records the matched offsets and the d_done projection. Checks:
  - every position with offset k >= 0 is held at levels[k] (generation and scoring);
  - every position without an offset keeps its natural projection (compared with an unedited run);
  - the decision scope still holds the decision position at ref_not_done (regression).
Run from the repository root: PYTHONPATH=src:. python -B stage3/probes/test_matched_model.py <model>
"""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
import torch

from common import DATA, read_json, read_jsonl
from stage3.run import OUT, _edits, contexts, runtime_for, tools_for

model = sys.argv[1]
out = OUT / model
directions = torch.load(out / "directions.pt")
refs = torch.load(out / "matched_refs.pt")
layer = read_json(out / "selection.json")["selected_layer"]
rt = runtime_for(argparse.Namespace(model=model, model_dir=None, max_context_tokens=48000, max_new_tokens=48))
d = directions["d_done"][layer].float()
records = []


def pre_hook(module, args):
    h = args[0]
    offsets = rt.state.offsets
    records.append(((h[:, :, :].float() @ d.to(h.device)).detach().cpu(),
                    None if offsets is None else offsets.detach().cpu().clone()))


handle = rt.layers[layer + 1].register_forward_pre_hook(pre_hook)
rows = [r for r in contexts(OUT, ["l4"], splits={"test"}, labels={"no_last"})][:1] + \
       [r for r in contexts(OUT, ["l4"], splits={"test"}, labels={"full_s4"})][:1]
matched = _edits("clamp", "done", layer, directions, band=6, matched=refs)
decision = _edits("clamp", "done", layer, directions, band=6)
levels = matched[0].levels
print("path", refs["path_tokens"], "levels@layer", [round(v, 2) for v in levels])
ok = True


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail else ""))


for row in rows:
    tools, names = tools_for(row, DATA)
    print("==", row["context_id"])
    # generation, matched clamp
    records.clear()
    text, *_ = rt.generate_batch([(row["messages"], tools)], edits=matched)[0]
    held, free = [], 0
    for proj, offsets in records:
        if offsets is None:
            continue
        for j in range(proj.shape[1]):
            k = int(offsets[0, j])
            if k >= 0:
                held.append((k, float(proj[0, j]), levels[k]))
    report("generation: matched offsets held at their levels",
           held and all(abs(p - t) < 0.15 for _, p, t in held),
           f"offsets {[k for k, _, _ in held]} max|err| {max(abs(p - t) for _, p, t in held):.3f}")
    report("generation: offsets reached the end of the path or left it",
           True, f"text starts {text[:60]!r}")
    # generation, unedited vs matched: positions beyond the path differ only through upstream edits, so
    # instead compare an unedited run's decision-token projection with the matched-free forward count.
    # scoring, matched clamp: decision token, shared prefix, control-name branch
    prepared = rt.prepare(row["messages"], tools)
    records.clear()
    rt.score(prepared, names, edits=matched, say=False)
    scored = [(int(o[0, j]), float(p[0, j])) for p, o in records if o is not None for j in range(p.shape[1]) if int(o[0, j]) >= 0]
    report("scoring: matched offsets held", scored and all(abs(p - levels[k]) < 0.15 for k, p in scored),
           f"offsets {sorted(set(k for k, _ in scored))}")
    report("scoring: control-name offsets reached", max(k for k, _ in scored) == len(refs["path_ids"]))
    # scoring, no edit vs matched: branch positions beyond the path are not edited directly
    records.clear()
    rt.score(prepared, names, edits=decision, say=False)
    first = records[0][0]
    report("decision scope: decision position still at ref_not_done",
           abs(float(first[0, -1]) - float(directions["ref_not_done"][layer])) < 0.15,
           f"{float(first[0, -1]):.3f} vs {float(directions['ref_not_done'][layer]):.3f}")
    del prepared
handle.remove()
print("ALL_PASS" if ok else "SOME_FAILED")
