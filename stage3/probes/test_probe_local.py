"""CPU unit test of probe_local.py's hooks with a toy model (identity decoder layers, band = layers 1, 2).

Checks: directions (u orthogonal to d_prog, random controls orthogonal to u / d_done / d_prog), the score()-like
call sequence (context, decision token, shared prefix, two branches with track/restore), loc targets held exactly
at path positions and nothing else edited, the c6_m hook equal to the repository matched clamp, the randm replay
(same displacement along the random vector, replay consumed, misalignment detected), inactive hooks.
Run from the repository root: PYTHONPATH=src:. python -B stage3/probes/test_probe_local.py
"""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from probe_local import Probe, build, zero_matched_edit
from stage3.hooks import Edit, ForwardState, InterventionHooks

torch.manual_seed(0)
d_model, n_layers, band = 16, 4, [1, 2]
path = (11, 12, 13)  # offsets 1..3
embed = torch.nn.Embedding(50, d_model)


class Layer(torch.nn.Module):
    def forward(self, h):
        return h.clone()


layers = torch.nn.ModuleList([Layer() for _ in range(n_layers)])
state = ForwardState()
rt = SimpleNamespace(layers=layers, state=state, hooks=InterventionHooks(layers, state, embed=embed))
e = torch.eye(d_model)
directions = {"d_prog": e[0].repeat(n_layers, 1), "d_done": e[1].repeat(n_layers, 1)}
refs = {"mean_not_done": torch.randn(len(path) + 1, n_layers, d_model),
        "mean_done": torch.randn(len(path) + 1, n_layers, d_model)}
tables = build(refs, directions, band)
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


for l in band:
    t = tables[l]
    check(f"L{l} u orthogonal to d_prog, unit", torch.allclose(t["u"] @ e[0], torch.zeros(4), atol=1e-6)
          and torch.allclose(t["u"].norm(dim=-1), torch.ones(4), atol=1e-6))
    for s in range(2):
        r = t[f"rand{s}"]
        check(f"L{l} rand{s} orthogonal to u, d_done, d_prog",
              torch.allclose((r * t["u"]).sum(-1), torch.zeros(4), atol=1e-5)
              and torch.allclose(r @ e[0], torch.zeros(4), atol=1e-6) and torch.allclose(r @ e[1], torch.zeros(4), atol=1e-6))

outputs = {}  # layer index -> output captured per forward (pre-hook on the next layer)


def capture(index):
    def pre_hook(module, args):
        outputs.setdefault(index, []).append(args[0].detach().clone())
    return pre_hook


capture_handles = [layers[l + 1].register_forward_pre_hook(capture(l)) for l in band]


def forward(ids, mode):
    state.mode = mode
    if mode == "prefill":
        state.fresh = True
    with torch.no_grad():
        h = embed(torch.tensor(ids))
        for layer in layers:
            h = layer(h)
    return h


def fake_score(edits, extra_branch=False):
    """The call pattern of Stage3Runtime.score: decision token, shared prefix, branches restored from a snapshot."""
    outputs.clear()
    with rt.hooks.active(edits):
        forward([[1, 2, 3]], "context")
        forward([[5]], "prefill")  # offset 0
        forward([[11, 12]], "continuation")  # offsets 1, 2
        snap = state.track()
        forward([[13, 40]], "continuation")  # offset 3 on path, offset 4 beyond
        state.restore(snap)
        forward([[30, 13]], "continuation")  # leaves the path
        if extra_branch:
            state.restore(snap)
            forward([[13]], "continuation")
    return {l: [o.clone() for o in outputs[l]] for l in band}


probe = Probe(rt, tables)
zero = zero_matched_edit(band[0], path, d_model)
natural = fake_score([zero])  # probe inactive: zero edit only
plain = fake_score([])
check("zero edit changes nothing", all(torch.equal(a, b) for l in band for a, b in zip(natural[l], plain[l])))
# forwards: 0 context, 1 decision, 2 prefix, 3 branch A, 4 branch B; positions and their offsets
edited = {(1, 0): 0, (2, 0): 1, (2, 1): 2, (3, 0): 3}
unedited = [(0, 0), (0, 1), (0, 2), (3, 1), (4, 0), (4, 1)]

probe.begin("loc")
loc = fake_score([zero])
loc_x = probe.end()
record = probe.record
last = band[-1]
check("loc: targets held at every path position (last band layer)",
      all(abs(float(loc[last][f][0, p] @ tables[last]["u"][k]) - float(tables[last]["target_u"][k])) < 1e-4
          for (f, p), k in edited.items()))
check("loc: first band layer also held", all(abs(float(loc[band[0]][f][0, p] @ tables[band[0]]["u"][k])
                                                 - float(tables[band[0]]["target_u"][k])) < 1e-4 for (f, p), k in edited.items()))
check("loc: nothing else edited", all(torch.allclose(loc[l][f][0, p], natural[l][f][0, p], atol=1e-6)
                                      for l in band for f, p in unedited))
check("loc: edited offsets 0..3 recorded", sorted(loc_x["edit_abs_by_offset"]) == [0, 1, 2, 3])
check("loc: max target error reported ~0", loc_x["max_target_error"] < 1e-4)
first_expected = {k: float(tables[band[0]]["target_u"][k] - natural[band[0]][f][0, p] @ tables[band[0]]["u"][k])
                  for (f, p), k in edited.items()}
check("loc: first-layer delta = target - natural projection",
      all(abs(loc_x["first_layer_delta_by_offset"][k] - v) < 1e-4 for k, v in first_expected.items()))

probe.begin("c6_m")
c6 = fake_score([zero])
probe.end()
repo = fake_score([Edit(layer=l, kind="clamp", direction=directions["d_done"][l], value=float(tables[l]["target_d"][0]),
                        scope="matched", levels=tuple(float(x) for x in tables[l]["target_d"]), path=path) for l in band])
check("c6_m hook equals the repository matched clamp", all(torch.allclose(a, b, atol=1e-5)
                                                          for l in band for a, b in zip(c6[l], repo[l])))

probe.begin("randm0", replay=record)
rand = fake_score([zero])
rand_x = probe.end()
check("randm: same |displacement| as loc", rand_x["edit_abs_by_offset"] == loc_x["edit_abs_by_offset"])
l0 = band[0]
ok_disp = True
for (f, p), k in edited.items():
    delta = record[l0][f - 1][2][0, p]  # forward f-1 among the hooked (non-context) forwards
    expected = natural[l0][f][0, p] + delta * tables[l0]["rand0"][k]
    ok_disp &= torch.allclose(rand[l0][f][0, p], expected, atol=1e-5)
check("randm: first band layer displaced by loc's delta along the random vector", ok_disp)
check("randm: nothing else edited", all(torch.allclose(rand[l][f][0, p], natural[l][f][0, p], atol=1e-6)
                                        for l in band for f, p in unedited))
check("randm: u-projection at the first band layer unchanged (random vector orthogonal to u)",
      all(abs(float((rand[l0][f][0, p] - natural[l0][f][0, p]) @ tables[l0]["u"][k])) < 1e-5 for (f, p), k in edited.items()))

probe.begin("randm1", replay=record)
try:
    fake_score([zero], extra_branch=True)
    probe.end()
    check("randm: misalignment detected", False)
except RuntimeError as error:
    probe.abort()
    check(f"randm: misalignment detected ({error})", True)

probe.close()
for h in capture_handles:
    h.remove()
check("hooks removed", not any(layer._forward_hooks for layer in layers) and not embed._forward_pre_hooks)
print("ALL_PASS" if ok else "SOME_FAILED")
