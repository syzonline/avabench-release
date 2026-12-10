"""Progress and completion directions from Full-chain residuals.

Only reachable Full-chain contexts from training operations are used:

  d_prog = mean over non-final steps of  mu(full_s{j+1}) - mu(full_s{j}),  j = 1..L-2
  d_done = mu(full_s{L}) - mu(full_s{L-1}),  orthogonalized against d_prog

Each difference is paired within a task before averaging, so task identity
cancels.  Unreachable (trap) conditions never enter the estimate.  Layers are
ranked on held-out validation operations by how well the projection separates
true completion from the penultimate state; the final layers are excluded.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import torch

from common import read_jsonl


def load_meta(root: Path, suites) -> dict[str, dict]:
    meta = {}
    for suite in suites:
        for row in read_jsonl(Path(root) / f"contexts/{suite}.jsonl"):
            row.pop("messages", None)
            meta[row["context_id"]] = row
    return meta


def load_acts(root: Path, suites) -> tuple[list[str], torch.Tensor]:
    ids, blocks = [], []
    for suite in suites:
        for shard in sorted((Path(root) / f"acts/{suite}").glob("shard_*.pt")):
            data = torch.load(shard)
            ids.extend(data["context_ids"])
            blocks.append(data["acts"])
    if not blocks:
        raise FileNotFoundError(f"no activation shards under {root}/acts")
    return ids, torch.cat(blocks).float()


def auc(positive: torch.Tensor, negative: torch.Tensor) -> float:
    """Mann-Whitney AUC of positive > negative."""

    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    values = torch.cat([positive, negative])
    ranks = values.argsort().argsort().double() + 1
    rank_sum = ranks[: len(positive)].sum().item()
    return (rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))


def _paired(meta, index, split, suites):
    """Per task: indices of full_s1..full_sL in order."""

    by_case = defaultdict(dict)
    for cid, row in meta.items():
        if row["split"] in split and row["suite"] in suites and row["label"].startswith("full_s") and cid in index:
            by_case[row["case_id"]][row["steps_done"]] = index[cid]
    out = []
    for steps in by_case.values():
        L = max(steps)
        if sorted(steps) == list(range(1, L + 1)):
            out.append([steps[j] for j in range(1, L + 1)])
    return out


def compute(ids, acts, meta, *, source_suites=("l4", "l3"), n_random=5, seed=0, exclude_last=5) -> dict:
    index = {cid: i for i, cid in enumerate(ids)}
    n_layers, d_model = acts.shape[1], acts.shape[2]
    train = _paired(meta, index, {"train"}, source_suites)
    val = _paired(meta, index, {"val"}, source_suites)
    if not train or not val:
        raise ValueError("need Full-chain contexts in both train and val splits")

    done_diff = torch.stack([acts[t[-1]] - acts[t[-2]] for t in train]).mean(0)  # [L, d]
    prog_terms = [acts[t[j + 1]] - acts[t[j]] for t in train for j in range(len(t) - 2)]
    prog_raw = torch.stack(prog_terms).mean(0)
    d_prog = prog_raw / prog_raw.norm(dim=-1, keepdim=True)
    done_orth = done_diff - (done_diff * d_prog).sum(-1, keepdim=True) * d_prog
    d_done = done_orth / done_orth.norm(dim=-1, keepdim=True)

    def project(rows, direction):
        return torch.einsum("nld,ld->nl", acts[rows], direction)

    train_done = project([t[-1] for t in train], d_done)
    train_pen = project([t[-2] for t in train], d_done)
    val_done = project([t[-1] for t in val], d_done)
    val_pen = project([t[-2] for t in val], d_done)
    pooled_sd = torch.sqrt((val_done.var(0) + val_pen.var(0)) / 2)

    generator = torch.Generator().manual_seed(seed)
    random = torch.randn(n_random, n_layers, d_model, generator=generator)
    for basis in (d_done, d_prog):
        random = random - (random * basis).sum(-1, keepdim=True) * basis
    random = random / random.norm(dim=-1, keepdim=True)

    stats = {
        "cosine_done_raw_prog": torch.nn.functional.cosine_similarity(done_diff, prog_raw, dim=-1),
        "done_raw_norm": done_diff.norm(dim=-1),
        "prog_raw_norm": prog_raw.norm(dim=-1),
        "gap": train_done.mean(0) - train_pen.mean(0),
        "ref_not_done": train_pen.mean(0),
        "ref_done": train_done.mean(0),
        "val_auc": torch.tensor([auc(val_done[:, l], val_pen[:, l]) for l in range(n_layers)]),
        "val_cohen_d": (val_done.mean(0) - val_pen.mean(0)) / pooled_sd,
    }
    lo, hi = max(1, round(n_layers / 4)), n_layers - exclude_last
    allowed = list(range(lo, hi))
    ranked = sorted(allowed, key=lambda l: (-round(float(stats["val_auc"][l]), 3), -float(stats["val_cohen_d"][l])))
    return {
        "d_done": d_done, "d_prog": d_prog, "random": random, **stats,
        "candidate_layers": ranked[:5], "allowed_layers": allowed,
        "n_train_tasks": len(train), "n_val_tasks": len(val), "source_suites": list(source_suites),
    }


def reference_levels(acts, ids, meta, direction: torch.Tensor, *, source_suites=("l4", "l3")) -> torch.Tensor:
    """Mean projection of train penultimate contexts on an arbitrary direction [L, d] -> [L]."""

    index = {cid: i for i, cid in enumerate(ids)}
    train = _paired(meta, index, {"train"}, source_suites)
    return torch.einsum("nld,ld->nl", acts[[t[-2] for t in train]], direction).mean(0)


def layer_report(directions: dict) -> list[dict]:
    rows = []
    for layer in range(directions["d_done"].shape[0]):
        rows.append({
            "layer": layer,
            "val_auc": round(float(directions["val_auc"][layer]), 4),
            "val_cohen_d": round(float(directions["val_cohen_d"][layer]), 3),
            "gap": round(float(directions["gap"][layer]), 3),
            "cos_done_prog_raw": round(float(directions["cosine_done_raw_prog"][layer]), 3),
            "allowed": layer in directions["allowed_layers"],
            "candidate": layer in directions["candidate_layers"],
        })
    return rows


def projections(ids, acts, directions, meta) -> list[dict]:
    """Projection of every context on d_done and d_prog at every layer (long format)."""

    proj_done = torch.einsum("nld,ld->nl", acts, directions["d_done"])
    proj_prog = torch.einsum("nld,ld->nl", acts, directions["d_prog"])
    rows = []
    for i, cid in enumerate(ids):
        row = meta[cid]
        for layer in range(acts.shape[1]):
            rows.append({
                "context_id": cid, "suite": row["suite"], "case_id": row["case_id"], "split": row["split"],
                "label": row["label"], "layer": layer,
                "proj_done": round(float(proj_done[i, layer]), 4), "proj_prog": round(float(proj_prog[i, layer]), 4),
            })
    return rows


def bootstrap_ci(values, *, n=2000, seed=0):
    values = torch.as_tensor(values, dtype=torch.float64)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    generator = torch.Generator().manual_seed(seed)
    draws = values[torch.randint(len(values), (n, len(values)), generator=generator)].mean(1)
    return float(values.mean()), float(draws.quantile(0.025)), float(draws.quantile(0.975))


def is_finite(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)
