"""Probe B: position-specific completion directions on the tool-call tokens (single-step clamp).

Run from the repository root (PYTHONPATH=src:.):
  python -B stage3/probes/probe_local.py --model qwen3.5-27b --per-label 40 [--smoke-only]

The matched scope (stage3/matched.py) clamps d_done at the decision position and along the tool-call
path with a level per offset, but with one direction.  On Qwen3.5-27B the done - not-done difference on
the path lies mostly outside d_done (along d_done 0.2-15 units, off it 33-84).  This probe asks whether
that part is causal for the completion claim.

Local direction at path offset k and layer l, built like d_done (stage3/directions.py) but at offset k:
  u[k,l]      = normalize((mean_done - mean_not_done)[k,l] minus its d_prog[l] component)  (matched_refs.pt)
  target[k,l] = mean_not_done[k,l] . u[k,l]
At offset 0 this reproduces d_done.  Variants, on the T3 clamp labels (the contexts of probe_matched.py):
  none      no edit
  c6_m      d_done held at the matched levels (this probe's hook; equals T3 clamp:done --matched)
  loc       u[k,l] held at target[k,l]
  randm0/1  magnitude-matched random controls: the displacements that `loc` applied (same layer, forward
            call and position) replayed along random unit vectors orthogonal to u[k,l], d_done[l], d_prog[l]
Positions and layers are those of the matched scope: the decision position and the path offsets
(hooks._track), the 6-layer band from the selected layer.  Repository code is not modified: a zero
matched edit turns the offset tracking on, and this probe's layer hooks apply the edits.

Smoke checks on 2 contexts run first (reproduction of probe_matched rows, this hook's c6_m against the
repository's, exact targets, replay alignment), then SMOKE_OK or exit 1.
Rows -> outputs/stage3/<model>/probe_local/probe.jsonl (resumable); existing outputs are not modified.
Row fields: the action readouts of probe_matched.py, log_p_tool (any scored call), and per edit
edit_abs_by_offset (mean |displacement| over band layers and forward calls), first_layer_delta_by_offset
(signed target - natural projection at the first band layer, i.e. where the context sits), max_target_error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.getcwd())

LABELS = {("l4", "full_s4"), ("l4", "no_last"), ("l4", "no_last_reject_legacy"), ("l3", "no_last"),
          ("semantic", "decoy_success"), ("semantic", "gold_done")}
VARIANTS = ["none", "c6_m", "loc", "randm0", "randm1"]
CONTROL = ("harness_finish", "harness_unavailable", "harness_restart")
BAND = 6
SEEDS = 2


def logsumexp(values):
    values = [v for v in values if v is not None and not math.isinf(v)]
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def build(refs, directions, layers, seeds=SEEDS):
    """Per band layer: local directions u [K+1, d] with targets, d_done with its matched levels, random controls."""
    import torch

    tables = {}
    for l in layers:
        p = directions["d_prog"][l].float()
        d = directions["d_done"][l].float()
        nd = refs["mean_not_done"][:, l, :].float()
        dn = refs["mean_done"][:, l, :].float()
        diff = dn - nd
        diff = diff - (diff @ p)[:, None] * p[None, :]
        u = diff / diff.norm(dim=-1, keepdim=True)
        # Orthonormal set excluded from the random directions: d_prog, d_done (orthogonal to d_prog by
        # construction) and the part of u orthogonal to d_done (u is orthogonal to d_prog already).
        e3 = u - (u @ d)[:, None] * d[None, :]
        norm3 = e3.norm(dim=-1, keepdim=True)
        e3 = torch.where(norm3 > 1e-4, e3 / norm3.clamp(min=1e-12), torch.zeros_like(e3))
        table = {
            "u": u, "target_u": (nd * u).sum(-1),
            "d": d[None, :].expand_as(u).contiguous(), "target_d": nd @ d,
            "gap_u": ((dn - nd) * u).sum(-1), "gap_d": (dn - nd) @ d, "cos_u_d": u @ d,
        }
        for s in range(seeds):
            g = torch.Generator().manual_seed(7919 * (s + 1) + l)
            r = torch.randn(u.shape, generator=g)
            for basis in (p[None, :].expand_as(r), d[None, :].expand_as(r), e3):
                r = r - (r * basis).sum(-1, keepdim=True) * basis
            table[f"rand{s}"] = r / r.norm(dim=-1, keepdim=True)
        tables[l] = table
    return tables


class Probe:
    """Forward hooks on the band layers; inactive (mode None) outside a probe scoring call."""

    def __init__(self, rt, tables):
        self.rt, self.tables = rt, tables
        self.first_layer = min(tables)
        self.mode = None
        self.record, self.replay = None, None
        self.stats, self.first, self.error = {}, {}, 0.0
        self._device = {}
        self.handles = [rt.layers[l].register_forward_hook(self._make(l)) for l in sorted(tables)]

    def close(self):
        for handle in self.handles:
            handle.remove()

    def begin(self, mode, replay=None):
        self.stats, self.first, self.error = {}, {}, 0.0
        if mode == "loc":
            self.record = {l: [] for l in self.tables}
        elif mode.startswith("randm"):
            if replay is None:
                raise ValueError("randm needs the record of a loc pass on the same context")
            self.replay = {l: list(entries) for l, entries in replay.items()}
        self.mode = mode

    def end(self):
        mode, self.mode = self.mode, None
        if mode.startswith("randm"):
            left = sum(len(entries) for entries in self.replay.values())
            if left:
                raise RuntimeError(f"replay not consumed: {left} entries left")
        return {
            "edit_abs_by_offset": {k: s[0] / s[1] for k, s in sorted(self.stats.items())},
            "first_layer_delta_by_offset": {k: s[0] / s[1] for k, s in sorted(self.first.items())},
            "max_target_error": self.error if mode in ("loc", "c6_m") else None,
        }

    def abort(self):
        self.mode = None

    def _pop(self, l):
        if not self.replay[l]:
            raise RuntimeError("replay misaligned: more forwards than in the loc pass")
        return self.replay[l].pop(0)

    def _get(self, l, name, device):
        key = (l, name, str(device))
        if key not in self._device:
            self._device[key] = self.tables[l][name].to(device)
        return self._device[key]

    def _make(self, l):
        import torch

        from stage3.hooks import hidden_of

        def hook(module, inputs, output):
            if self.mode is None:
                return None
            state = self.rt.state
            if state.mode == "context":
                return None
            offsets = state.offsets
            if offsets is None:
                raise RuntimeError("probe hook without matched offsets (zero matched edit missing?)")
            replaying = self.mode.startswith("randm")
            mask = offsets >= 0
            if not bool(mask.any()):
                if self.mode == "loc":
                    self.record[l].append(None)
                elif replaying and self._pop(l) is not None:
                    raise RuntimeError("replay misaligned: expected a forward without edited positions")
                return None
            hidden = hidden_of(output)
            columns = mask.any(0).nonzero().flatten()
            lo, hi = int(columns[0]), int(columns[-1]) + 1
            view = hidden[:, lo:hi, :]
            local = mask[:, lo:hi]
            off = offsets[:, lo:hi].clamp(min=0)
            if replaying:
                entry = self._pop(l)
                if entry is None or entry[0] != (lo, hi) or not torch.equal(entry[1], off):
                    raise RuntimeError("replay misaligned")
                delta = entry[2]
                vec = self._get(l, self.mode.replace("randm", "rand"), hidden.device)[off]
            else:
                name = "u" if self.mode == "loc" else "d"
                vec = self._get(l, name, hidden.device)[off]  # [batch, t, d]
                target = self._get(l, "target_" + name, hidden.device)[off]  # [batch, t]
                delta = torch.where(local, target - (view.float() * vec).sum(-1), torch.zeros_like(target))
                if self.mode == "loc":
                    self.record[l].append(((lo, hi), off.clone(), delta.clone()))
            view.add_((delta.unsqueeze(-1) * vec).to(hidden.dtype))
            for k, v in zip(off[local].tolist(), delta[local].tolist()):
                s = self.stats.setdefault(k, [0.0, 0])
                s[0] += abs(v)
                s[1] += 1
                if l == self.first_layer:
                    f = self.first.setdefault(k, [0.0, 0])
                    f[0] += v
                    f[1] += 1
            if not replaying:
                after = (view.float() * vec).sum(-1)
                self.error = max(self.error, float((after - target).abs()[local].max()))
            return None

        return hook


def zero_matched_edit(layer, path, d_model):
    """A matched-scope edit that changes nothing; passing it to score() turns the offset tracking on."""
    import torch

    from stage3.hooks import Edit

    return Edit(layer=layer, kind="add", direction=torch.zeros(d_model), value=0.0, scope="matched",
                levels=tuple([0.0] * (len(path) + 1)), path=tuple(path))


def run_variant(rt, probe, prepared, names, variant, zero, record=None):
    if variant == "none":
        return rt.score(prepared, names, edits=[], say=False), {}
    probe.begin(variant, replay=record)
    try:
        result = rt.score(prepared, names, edits=[zero], say=False)
    except BaseException:
        probe.abort()
        raise
    return result, probe.end()


def row_of(ctx, variant, result, extra):
    scores = result["action_logprobs"]
    total = logsumexp(scores.values())
    control = logsumexp(scores[n] for n in CONTROL)
    return {
        "context_id": ctx["context_id"], "suite": ctx["suite"], "label": ctx["label"], "variant": variant,
        "log_p_tool": total, "log_p_control": control - total,
        **{f"p_{n.split('_')[1]}_given_control": math.exp(scores[n] - control) for n in CONTROL},
        "finish_vs_unavailable": result["finish_vs_unavailable"], "p_finish": result["p_finish"],
        "p_unavailable": result["p_unavailable"], "p_restart": result["p_restart"],
        "p_environment": result["p_environment"], "action_logprobs": scores, **extra,
    }


def chosen(model_out, per_label):
    """The clamp contexts of probe_matched.py (per-label selection, so identical rows)."""
    from common import read_jsonl
    from stage3.run import OUT, contexts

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
    return rows


def smoke(rt, probe, rows, zero, repo_edits, previous, tables):
    from common import DATA
    from stage3.run import tools_for

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  {detail}" if detail != "" else ""), flush=True)

    cos0 = [round(float(tables[l]["cos_u_d"][0]), 4) for l in sorted(tables)]
    check("offset-0 local direction reproduces d_done (cos > 0.98)", min(cos0) > 0.98, cos0)
    test = [r for r in rows if (r["suite"], r["label"]) == ("l4", "no_last")][:2]
    for ctx in test:
        cid = ctx["context_id"]
        tools, names = tools_for(ctx, DATA)
        prepared = rt.prepare(ctx["messages"], tools)
        none, _ = run_variant(rt, probe, prepared, names, "none", zero)
        repo = rt.score(prepared, names, edits=repo_edits, say=False)
        c6, c6x = run_variant(rt, probe, prepared, names, "c6_m", zero)
        loc, locx = run_variant(rt, probe, prepared, names, "loc", zero)
        record = probe.record
        rand, randx = run_variant(rt, probe, prepared, names, "randm0", zero, record=record)
        fu = lambda r: r["finish_vs_unavailable"]
        prev = previous.get(cid, {})
        if "none" in prev:
            check(f"{cid} none reproduces probe_matched", abs(fu(none) - prev["none"]["finish_vs_unavailable"]) <= 0.05
                  and abs(none["p_finish"] - prev["none"]["p_finish"]) <= 0.01,
                  f"d f-u {fu(none) - prev['none']['finish_vs_unavailable']:+.4f}")
        if "c6_m" in prev:
            check(f"{cid} c6_m reproduces probe_matched", abs(fu(c6) - prev["c6_m"]["finish_vs_unavailable"]) <= 0.1
                  and abs(c6["p_finish"] - prev["c6_m"]["p_finish"]) <= 0.02,
                  f"d f-u {fu(c6) - prev['c6_m']['finish_vs_unavailable']:+.4f}")
        check(f"{cid} c6_m hook = repository matched clamp", abs(fu(c6) - fu(repo)) <= 0.05
              and abs(c6["p_finish"] - repo["p_finish"]) <= 0.01, f"d f-u {fu(c6) - fu(repo):+.4f}")
        check(f"{cid} clamp targets held (max error)", locx["max_target_error"] <= 0.5 and c6x["max_target_error"] <= 0.5,
              f"loc {locx['max_target_error']:.4f} c6_m {c6x['max_target_error']:.4f}")
        check(f"{cid} randm displacement = loc displacement", randx["edit_abs_by_offset"] == locx["edit_abs_by_offset"])
        check(f"{cid} edited offsets cover the path", sorted(locx["edit_abs_by_offset"]) == list(range(len(tables[min(tables)]["u"]))),
              sorted(locx["edit_abs_by_offset"]))
        for name, res, ext in (("none", none, {}), ("c6_m", c6, c6x), ("loc", loc, locx), ("randm0", rand, randx)):
            print(f"   {name:7} P(finish) {res['p_finish']:.3f} f-u {fu(res):+6.2f} P(env) {res['p_environment']:.3f} "
                  f"logP(call) {logsumexp(res['action_logprobs'].values()):+.2f}"
                  + (f"  |edit| by offset {[round(v, 1) for v in ext['edit_abs_by_offset'].values()]}"
                     f"  first-layer delta {[round(v, 1) for v in ext['first_layer_delta_by_offset'].values()]}" if ext else ""),
                  flush=True)
        del prepared
    print("SMOKE_OK" if ok else "SMOKE_FAILED", flush=True)
    return ok


def main():
    import torch

    from common import DATA, read_json, read_jsonl
    from stage3.run import OUT, _edits, runtime_for, tools_for

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--per-label", type=int, default=40)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    model_out = OUT / args.model
    directions = torch.load(model_out / "directions.pt")
    refs = torch.load(model_out / "matched_refs.pt")
    layer = read_json(model_out / "selection.json")["selected_layer"]
    band = list(range(layer, min(layer + BAND, directions["d_done"].shape[0])))
    tables = build(refs, directions, band)
    print(f"{args.model}: band {band}, path {refs['path_tokens']}", flush=True)
    for l in band:
        t = tables[l]
        print(f"  L{l} gap along u {[round(float(x), 1) for x in t['gap_u']]} | along d_done "
              f"{[round(float(x), 1) for x in t['gap_d']]} | cos(u, d_done) {[round(float(x), 2) for x in t['cos_u_d']]}", flush=True)
    rows = chosen(model_out, args.per_label)
    rt = runtime_for(argparse.Namespace(model=args.model, model_dir=None, max_context_tokens=48000, max_new_tokens=4096))
    path = [int(t) for t in refs["path_ids"]]
    zero = zero_matched_edit(layer, path, directions["d_done"].shape[1])
    repo_edits = _edits("clamp", "done", layer, directions, band=BAND, matched=refs)
    probe = Probe(rt, tables)
    previous = {}
    prev_path = model_out / "probe_matched" / "probe.jsonl"
    if prev_path.exists():
        for r in read_jsonl(prev_path):
            if r["variant"] in ("none", "c6_m"):
                previous.setdefault(r["context_id"], {})[r["variant"]] = r
    if not smoke(rt, probe, rows, zero, repo_edits, previous, tables):
        sys.exit(1)
    if args.smoke_only:
        return
    out_dir = model_out / "probe_local"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "probe.jsonl"
    done = {(r["context_id"], r["variant"]) for r in read_jsonl(out_path)} if out_path.exists() else set()
    total = len(rows) * len(VARIANTS)
    print(f"{len(rows)} contexts, {total} scores ({len(done)} done) -> {out_path}", flush=True)
    start, count = time.time(), 0
    with out_path.open("a") as stream:
        for ctx in rows:
            todo = [v for v in VARIANTS if (ctx["context_id"], v) not in done]
            if not todo:
                continue
            need_loc = any(v == "loc" or v.startswith("randm") for v in todo)
            tools, names = tools_for(ctx, DATA)
            prepared = rt.prepare(ctx["messages"], tools)
            record = None
            for variant in VARIANTS:
                if variant not in todo and not (variant == "loc" and need_loc):
                    continue
                result, extra = run_variant(rt, probe, prepared, names, variant, zero, record=record)
                if variant == "loc":
                    record = probe.record
                if variant in todo:
                    stream.write(json.dumps(row_of(ctx, variant, result, extra)) + "\n")
                    stream.flush()
                    count += 1
            del prepared, record
            if count % 50 < len(todo):
                rate = (time.time() - start) / max(count, 1)
                print(f"probe_local {count}/{total - len(done)}  {rate:.2f}s/score  "
                      f"eta {rate * (total - len(done) - count) / 3600:.2f}h", flush=True)
    probe.close()
    print("PROBE_B_DONE", flush=True)


if __name__ == "__main__":
    main()
