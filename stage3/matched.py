"""Position-matched reference levels for interventions after the decision position.

d_done and its reference levels (ref_not_done, gap) are measured at the decision
position, the last prompt token.  The action is chosen a few tokens later: every tool
call starts with the same text (Qwen3 ``<tool_call>\\n{"name": "``, Qwen3.5
``<tool_call>\\n<function``), the next token picks the tool, and the control tools
share a further name prefix (``harness``) before the token that picks finish /
unavailable / restart.  At these positions the residual stream sits at other levels
along d_done, so one value measured at the decision position is not a matched level
there (single-step probes, 2026-11-27).

The reference path is that text: the token prefix shared by every tool name plus the
prefix shared by the control-tool names.  `measure` teacher-forces the path after the
decision position of the reference contexts (the train Full-chain contexts that define
d_done: penultimate = not done, final = done) and stores the mean residual at every
offset 0..len(path) and every layer.  The level of any direction at offset k is its
projection on that mean, so

  clamp (scope "matched")  holds offset k at the mean not-done projection at offset k;
  add   (scope "matched")  adds coef x the done - not-done gap measured at offset k.

Offset 0 reproduces ref_not_done and gap.  On the not-done contexts the control-name
part of the path is forced (their natural next call is an environment tool): the level
there is that of a not-done state writing the control-tool name, matched in tokens.
Positions after the path (the rest of the tool name, the arguments) have no matched
level and are not edited.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

CONTROL_PREFIX = "harness_"


def _lcp(sequences):
    sequences = [list(s) for s in sequences]
    prefix = sequences[0]
    for ids in sequences[1:]:
        n = 0
        while n < min(len(prefix), len(ids)) and prefix[n] == ids[n]:
            n += 1
        prefix = prefix[:n]
    return prefix


def call_path(rt, names) -> tuple[list[int], int]:
    """(path token ids, length of the part shared by every tool name) for one tool set."""

    shared = _lcp([rt._candidate_ids(n) for n in names])
    control = _lcp([rt._candidate_ids(n) for n in names if n.startswith(CONTROL_PREFIX)])
    if not shared or control[: len(shared)] != shared:
        raise ValueError("tool names share no call prefix")
    return control, len(shared)


def reference_contexts(model_out: Path, output_root: Path, source_suites) -> tuple[list[dict], list[dict]]:
    """Context rows of the train Full-chain pairs that define d_done: (penultimate, final)."""

    from common import read_jsonl
    from stage3 import directions as D

    meta = D.load_meta(output_root, source_suites)
    captured = [r["context_id"] for r in read_jsonl(model_out / "readouts.jsonl")]
    index = {cid: i for i, cid in enumerate(captured)}
    pairs = D._paired(meta, index, {"train"}, source_suites)
    wanted = {captured[t[-2]]: "not_done" for t in pairs} | {captured[t[-1]]: "done" for t in pairs}
    rows = {"not_done": [], "done": []}
    for suite in source_suites:
        for row in read_jsonl(Path(output_root) / f"contexts/{suite}.jsonl"):
            if row["context_id"] in wanted:
                rows[wanted[row["context_id"]]].append(row)
    return rows["not_done"], rows["done"]


def measure(rt, model_out: Path, output_root: Path, data, source_suites=("l4", "l3"), limit=None, log=print) -> dict:
    """Mean residual at offsets 0..len(path), every layer, on not-done and done reference contexts."""

    import torch

    from stage3.run import tools_for

    not_done, done = reference_contexts(model_out, output_root, source_suites)
    if limit:
        not_done, done = not_done[:limit], done[:limit]
    path, n_shared, sums, counts, skipped = None, None, {}, defaultdict(int), []
    for group, rows in (("not_done", not_done), ("done", done)):
        for count, row in enumerate(rows, 1):
            tools, names = tools_for(row, data)
            row_path, row_shared = call_path(rt, names)
            if path is None:
                path, n_shared = row_path, row_shared
            if row_path != path:
                skipped.append(row["context_id"])
                continue
            ids = rt.render(row["messages"], tools)[0].tolist()
            captured = {}

            def make(index):
                def hook(module, inputs, output):
                    from stage3.hooks import hidden_of

                    captured[index] = hidden_of(output)[0].detach().float()  # [positions, d], on the GPU
                return hook

            cache = rt._cache_of(rt._forward(rt._ids(ids[:-1]), mode="context", logits_to_keep=1))
            handles = [layer.register_forward_hook(make(i)) for i, layer in enumerate(rt.layers)]
            try:  # decision token + path only (positions 0..len(path))
                rt._forward(rt._ids([ids[-1]] + path), cache, mode="context", logits_to_keep=1)
            finally:
                for handle in handles:
                    handle.remove()
            stacked = torch.stack([captured[i] for i in range(len(rt.layers))], dim=1).cpu()  # [offsets, layers, d]
            sums[group] = stacked if group not in sums else sums[group] + stacked
            counts[group] += 1
            del cache
            if count % 50 == 0 or count == len(rows):
                log(f"matched refs {group} {count}/{len(rows)}")
    if not counts["not_done"] or not counts["done"]:
        raise ValueError("no reference contexts measured")
    return {
        "path_ids": path, "path_tokens": [rt.tokenizer.decode([t]) for t in path], "n_shared": n_shared,
        "mean_not_done": sums["not_done"] / counts["not_done"], "mean_done": sums["done"] / counts["done"],
        "n_not_done": counts["not_done"], "n_done": counts["done"], "skipped": skipped,
        "source_suites": list(source_suites),
    }


def levels(refs: dict, layer: int, direction, kind: str, *, coef: float = 1.0, gap_direction=None) -> list[float]:
    """Per-offset values of one edit: clamp = mean not-done projection; add = coef x done - not-done gap
    along `gap_direction` (d_done; also for control directions, as in the decision-scope add)."""

    import torch

    direction = direction.float()
    if kind == "clamp":
        return [float(v) for v in refs["mean_not_done"][:, layer, :] @ direction]
    if kind == "add":
        gap_direction = (direction if gap_direction is None else gap_direction).float()
        diff = refs["mean_done"][:, layer, :] - refs["mean_not_done"][:, layer, :]
        return [coef * float(v) for v in diff @ gap_direction]
    raise ValueError(kind)


def check(refs: dict, directions: dict, layers) -> list[dict]:
    """Offset 0 must reproduce ref_not_done and gap (same contexts, same position)."""

    out = []
    for layer in layers:
        d = directions["d_done"][layer]
        ref0 = levels(refs, layer, d, "clamp")[0]
        gap0 = levels(refs, layer, d, "add", coef=1.0)[0]
        out.append({"layer": layer, "ref_offset0": round(ref0, 3), "ref_not_done": round(float(directions["ref_not_done"][layer]), 3),
                    "gap_offset0": round(gap0, 3), "gap": round(float(directions["gap"][layer]), 3)})
    return out
