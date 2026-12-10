"""Residual-stream capture and rank-one interventions on decoder-block outputs.

An intervention changes only the component of the residual stream along one
unit direction at the output of a decoder block; the remaining d-1 dimensions
are untouched.  Two kinds are supported:

  add    h <- h + c * d                       (sufficiency: inject the direction)
  clamp  h <- h + (t - <h, d>) * d            (necessity: hold the projection at a
                                               reference level t, e.g. the mean
                                               "not yet done" value)

Scopes:
  "decision"  the last prompt position and every later position (candidate-action
              tokens during scoring, generated tokens during rollouts), all with the
              one value measured at the decision position.
  "all"       every position.
  "matched"   position-matched: the decision position (offset 0) and the following
              positions whose tokens follow the reference path, the tool-call text
              every call starts with (plus the shared control-tool name prefix); offset
              k gets its own value `levels[k]`, measured at offset k on reference
              contexts with the same tokens (stage3/matched.py).  Positions that leave
              the path, or lie beyond it, are not edited.

The "decision" scope is enforced from the shape of each forward call: a multi-token
forward that is not a continuation is a prefill, in which only the last position is a
decision position.  The "matched" scope tracks offsets and tokens with a pre-hook on
the input embeddings, which sees the token ids of every forward call: the first
forward of a decision ("fresh", set by the runtime) holds the decision position as
its last position; every later forward continues the offsets, and a row stays on the
path while each token equals the path token at its offset.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterable


def hidden_of(output: Any):
    if hasattr(output, "ndim"):
        return output
    if isinstance(output, (tuple, list)) and output and hasattr(output[0], "ndim"):
        return output[0]
    raise TypeError(f"decoder block output has no hidden tensor: {type(output)!r}")


@dataclass
class ForwardState:
    """Set by the runtime before each forward call."""

    mode: str = "prefill"  # context (no decision-scope edits) | prefill | continuation
    capture: bool = False
    captured: dict = field(default_factory=dict)
    # "matched" scope bookkeeping (stage3/matched.py); maintained by the embedding pre-hook.
    fresh: bool = False  # the next non-context forward starts a decision (its last position = offset 0)
    next_offset: int = 0  # offset of the first position of the next continuation forward
    on_path: Any = None  # [batch] bool: the row's tokens so far follow the reference path
    offsets: Any = None  # [batch, T] long for the current forward; -1 = not edited

    def track(self):
        """Snapshot of the matched-scope position (restored before each scoring branch)."""
        return self.next_offset, None if self.on_path is None else self.on_path.clone()

    def restore(self, snapshot):
        self.next_offset, on_path = snapshot
        self.on_path = None if on_path is None else on_path.clone()


@dataclass(frozen=True)
class Edit:
    layer: int
    kind: str  # add | clamp
    direction: Any  # unit vector, torch tensor [d]
    value: float  # coefficient (add) or target projection (clamp); for "matched", levels[0]
    scope: str = "decision"
    levels: tuple | None = None  # "matched": value per offset 0..len(path)
    path: tuple = ()  # "matched": reference token ids after the decision position


class InterventionHooks:
    def __init__(self, layers, state: ForwardState, embed=None):
        self.layers = layers
        self.state = state
        self.embed = embed  # input-embedding module; needed for the "matched" scope

    def _tail(self, hidden, scope):
        if scope == "all" or self.state.mode == "continuation" or hidden.shape[1] == 1:
            return slice(None)
        return slice(hidden.shape[1] - 1, None)

    def _applies(self, edit) -> bool:
        return edit.scope == "all" or self.state.mode != "context"

    def _track(self, path):
        """Pre-hook on the input embeddings: offsets and path membership of this forward's positions."""
        import torch

        state = self.state
        n_path = len(path)

        def pre_hook(module, args):
            ids = args[0] if args else None
            if ids is None or not hasattr(ids, "ndim") or ids.ndim != 2:
                raise RuntimeError("matched scope: the embedding forward did not receive token ids")
            batch, width = ids.shape
            offsets = torch.full((batch, width), -1, dtype=torch.long, device=ids.device)
            if state.mode == "context":
                state.offsets = None
                return None
            if state.fresh:
                state.fresh = False
                offsets[:, -1] = 0
                state.on_path = torch.ones(batch, dtype=torch.bool, device=ids.device)
                state.next_offset = 1
            else:
                if state.on_path is None:
                    raise RuntimeError("matched scope: continuation forward without a decision forward")
                on_path = state.on_path
                for j in range(width):
                    k = state.next_offset + j
                    if k > n_path:
                        on_path = torch.zeros_like(on_path)
                        break
                    on_path = on_path & (ids[:, j] == path[k - 1])
                    offsets[:, j] = torch.where(on_path, torch.full_like(offsets[:, j], k), offsets[:, j])
                state.on_path = on_path
                state.next_offset += width
            state.offsets = offsets
            return None

        return pre_hook

    @contextmanager
    def active(self, edits: Iterable[Edit] = (), capture_layers: Iterable[int] = ()):
        import torch

        edits = list(edits)
        by_layer = {}
        for edit in edits:
            by_layer.setdefault(edit.layer, []).append(edit)
        matched = [e for e in edits if e.scope == "matched"]
        paths = {tuple(e.path) for e in matched}
        if len(paths) > 1:
            raise ValueError("matched edits with different reference paths")
        for edit in matched:
            if edit.levels is None or len(edit.levels) != len(edit.path) + 1:
                raise ValueError("matched edit needs one level per offset 0..len(path)")
        capture_layers = set(capture_layers)
        handles = []
        cache = {}

        def make(index):
            def hook(module, inputs, output):
                hidden = hidden_of(output)
                for edit in by_layer.get(index, ()):
                    if not self._applies(edit):
                        continue
                    key = (index, id(edit))
                    if key not in cache:
                        cache[key] = edit.direction.to(device=hidden.device, dtype=edit.direction.dtype).float()
                        if edit.levels is not None:
                            cache[(key, "levels")] = torch.tensor(edit.levels, dtype=torch.float32, device=hidden.device)
                    direction = cache[key]
                    if edit.scope == "matched":
                        offsets = self.state.offsets
                        if offsets is None:
                            continue
                        mask = offsets >= 0  # [batch, T]
                        columns = mask.any(0).nonzero().flatten()
                        if columns.numel() == 0:
                            continue
                        lo, hi = int(columns[0]), int(columns[-1]) + 1  # edited offsets are contiguous
                        view = hidden[:, lo:hi, :]
                        local = mask[:, lo:hi]
                        level = cache[(key, "levels")][offsets[:, lo:hi].clamp(min=0)]  # [batch, hi-lo]
                        if edit.kind == "add":
                            delta = torch.where(local, level, torch.zeros_like(level))
                        elif edit.kind == "clamp":
                            delta = torch.where(local, level - view.float() @ direction, torch.zeros_like(level))
                        else:
                            raise ValueError(edit.kind)
                        view.add_((delta.unsqueeze(-1) * direction).to(hidden.dtype))
                        continue
                    region = self._tail(hidden, edit.scope)
                    view = hidden[:, region, :]
                    if edit.kind == "add":
                        view.add_((direction * edit.value).to(hidden.dtype))
                    elif edit.kind == "clamp":
                        projection = view.float() @ direction
                        view.add_(((edit.value - projection).unsqueeze(-1) * direction).to(hidden.dtype))
                    else:
                        raise ValueError(edit.kind)
                if self.state.capture and index in capture_layers and index not in self.state.captured:
                    self.state.captured[index] = hidden[:, -1, :].detach().float().cpu()  # [batch, d]
                return None

            return hook

        touched = set(by_layer) | capture_layers
        try:
            if matched:
                if self.embed is None:
                    raise ValueError("matched scope needs the input-embedding module")
                self.state.offsets = None
                handles.append(self.embed.register_forward_pre_hook(self._track(tuple(matched[0].path))))
            for index in sorted(touched):
                handles.append(self.layers[index].register_forward_hook(make(index)))
            yield self
        finally:
            for handle in handles:
                handle.remove()
            self.state.offsets = None
            self.state.on_path = None
