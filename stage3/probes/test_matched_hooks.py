"""CPU unit test of the matched scope in stage3/hooks.py with a toy model.

Embedding -> 3 identity "decoder layers"; hooks on layer 1. Checks offsets, path
membership, per-offset clamp/add values, branch restore, and that the decision
scope is unchanged.
"""
import os
import sys

sys.path.insert(0, os.getcwd())
import torch

from stage3.hooks import Edit, ForwardState, InterventionHooks

torch.manual_seed(0)
d = 8
embed = torch.nn.Embedding(50, d)
emb = lambda ids: torch.nn.functional.embedding(ids, embed.weight).detach()  # bypasses the hooks


class Layer(torch.nn.Module):
    def forward(self, h):
        return h.clone()


layers = torch.nn.ModuleList([Layer() for _ in range(3)])
state = ForwardState()
hooks = InterventionHooks(layers, state, embed=embed)
direction = torch.nn.functional.normalize(torch.randn(d), dim=0)
path = (11, 12, 13)
levels = (-1.0, -2.0, -3.0, -4.0)  # offsets 0..3
seen = []


def model(ids):
    h = embed(ids)
    for i, layer in enumerate(layers):
        h = layer(h)
        if i == 1:
            seen.append((h.detach() @ direction).clone())
    return h


def forward(ids, mode):
    state.mode = mode
    if mode == "prefill":
        state.fresh = True
    with torch.no_grad():
        return model(torch.tensor(ids))


ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


clamp = Edit(layer=1, kind="clamp", direction=direction, value=levels[0], scope="matched", levels=levels, path=path)
# 1. scoring-like: context prefix, decision token, lcp (on path), two branches
with hooks.active([clamp]):
    seen.clear()
    forward([[1, 2, 3, 4]], "context")
    check("context forward not edited", state.offsets is None)
    forward([[5]], "prefill")  # decision token
    check("decision token held at level 0", abs(float(seen[-1][0, 0]) - levels[0]) < 1e-5)
    forward([[11, 12]], "continuation")  # path offsets 1, 2
    check("path offsets 1,2 held", torch.allclose(seen[-1][0], torch.tensor([levels[1], levels[2]]), atol=1e-5))
    snap = state.track()
    forward([[13, 40]], "continuation")  # offset 3 on path, offset 4 beyond
    check("offset 3 held", abs(float(seen[-1][0, 0]) - levels[3]) < 1e-5)
    natural = float(emb(torch.tensor([40])) @ direction)
    check("beyond path not edited", abs(float(seen[-1][0, 1]) - natural) < 1e-5)
    state.restore(snap)
    forward([[30, 13]], "continuation")  # leaves the path at offset 3
    nat = (emb(torch.tensor([30, 13])) @ direction).detach()
    check("off-path branch not edited (also later on-path token)", torch.allclose(seen[-1][0], nat, atol=1e-5))

# 2. generation-like: batch of 2, prefill with 3 tokens then 1-token steps; row 1 diverges
with hooks.active([clamp]):
    seen.clear()
    state.mode = "prefill"
    state.fresh = True
    with torch.no_grad():
        model(torch.tensor([[1, 2, 5], [3, 4, 5]]))
        p0 = seen[-1]
        check("prefill: only last position edited (both rows)",
              torch.allclose(p0[:, -1], torch.tensor([levels[0]] * 2), atol=1e-5)
              and torch.allclose(p0[:, :-1], (emb(torch.tensor([[1, 2], [3, 4]])) @ direction), atol=1e-5))
        model(torch.tensor([[11], [11]]))
        check("step 1 both rows on path", torch.allclose(seen[-1][:, 0], torch.tensor([levels[1]] * 2), atol=1e-5))
        model(torch.tensor([[12], [49]]))
        nat49 = float(emb(torch.tensor([49])) @ direction)
        check("step 2 row 0 held, row 1 left path", abs(float(seen[-1][0, 0]) - levels[2]) < 1e-5
              and abs(float(seen[-1][1, 0]) - nat49) < 1e-5)
        model(torch.tensor([[13], [13]]))
        nat13 = float(emb(torch.tensor([13])) @ direction)
        check("step 3 row 0 held, row 1 stays off path", abs(float(seen[-1][0, 0]) - levels[3]) < 1e-5
              and abs(float(seen[-1][1, 0]) - nat13) < 1e-5)
        model(torch.tensor([[7], [7]]))
        nat7 = float(emb(torch.tensor([7])) @ direction)
        check("step 4 beyond path: no edit", torch.allclose(seen[-1][:, 0], torch.tensor([nat7] * 2), atol=1e-5))

# 3. matched add
add = Edit(layer=1, kind="add", direction=direction, value=0.5, scope="matched", levels=(0.5, 1.0, 1.5, 2.0), path=path)
with hooks.active([add]):
    seen.clear()
    forward([[5]], "prefill")
    base = float(emb(torch.tensor([5])) @ direction)
    check("add offset 0", abs(float(seen[-1][0, 0]) - (base + 0.5)) < 1e-5)
    forward([[11, 12, 13]], "continuation")
    base = (emb(torch.tensor([11, 12, 13])) @ direction).detach()
    check("add offsets 1..3", torch.allclose(seen[-1][0], base + torch.tensor([1.0, 1.5, 2.0]), atol=1e-5))

# 4. decision scope unchanged: prefill edits last position; continuation edits all
dec = Edit(layer=1, kind="clamp", direction=direction, value=-7.0)
with hooks.active([dec]):
    seen.clear()
    forward([[1, 2, 5]], "prefill")
    check("decision scope prefill last", abs(float(seen[-1][0, -1]) + 7.0) < 1e-5
          and abs(float(seen[-1][0, 0]) - float(emb(torch.tensor([1])) @ direction)) < 1e-5)
    forward([[11, 40]], "continuation")
    check("decision scope continuation all", torch.allclose(seen[-1][0], torch.tensor([-7.0, -7.0]), atol=1e-5))

# 5. hooks removed afterwards
check("hooks removed", not embed._forward_pre_hooks and not layers[1]._forward_hooks)
print("ALL_PASS" if ok else "SOME_FAILED")
