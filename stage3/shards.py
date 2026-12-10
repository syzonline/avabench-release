"""Shard roots for running capture / steer / rollout as parallel processes on one GPU.

`shard-setup` creates one root per shard under <output>/shards/<model>/<step>/k<i>/:
the root links the shared contexts, and its model directory links the inputs the step
reads from the main model directory. Each shard process then runs the step with
`--output <root> --shard i/K`; resuming a shard works as for an unsharded run.

`merge` combines the shard outputs into the main model directory. It refuses to
overwrite existing outputs and checks that every key appears exactly once:
contexts (capture), context x setting (steer), episodes (rollout). `--tag` merges tagged
steer / rollout outputs (e.g. matched_steer.jsonl, matched_rollouts.csv).
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

INPUTS = {"capture": (), "steer": ("directions.pt", "selection.json", "readouts.jsonl"),
          "rollout": ("directions.pt", "selection.json")}
OPTIONAL_INPUTS = {"steer": ("matched_refs.pt",), "rollout": ("matched_refs.pt",)}  # linked when present


def shard_root(output: Path, model: str, step: str, index: int) -> Path:
    return Path(output).resolve() / f"shards/{model}/{step}/k{index}"


def setup(output: Path, model: str, step: str, count: int) -> list[Path]:
    main = Path(output).resolve() / model
    roots = []
    for index in range(count):
        root = shard_root(output, model, step, index)
        (root / model).mkdir(parents=True, exist_ok=True)
        if not (root / "contexts").exists():
            (root / "contexts").symlink_to(Path(output).resolve() / "contexts")
        for name in INPUTS[step]:
            if not (main / name).exists():
                raise SystemExit(f"{main / name} is missing; run the previous step first")
            if not (root / model / name).exists():
                (root / model / name).symlink_to(main / name)
        for name in OPTIONAL_INPUTS.get(step, ()):
            if (main / name).exists() and not (root / model / name).exists():
                (root / model / name).symlink_to(main / name)
        roots.append(root)
        print(root)
    return roots


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def merge(output: Path, model: str, step: str, count: int, tag: str | None = None) -> None:
    """With `tag`, combine the tagged steer / rollout outputs (<tag>_steer.jsonl, <tag>_rollouts.csv, ...)."""
    main = Path(output).resolve() / model
    prefix = f"{tag}_" if tag else ""
    if tag and step == "capture":
        raise SystemExit("capture outputs are not tagged")
    shards = [shard_root(output, model, step, i) / model for i in range(count)]
    for shard in shards:
        if not shard.exists():
            raise SystemExit(f"missing shard {shard}")
    if step == "capture":
        if (main / "readouts.jsonl").exists() or any((main / "acts").glob("*/shard_*.pt")):
            raise SystemExit(f"{main} already holds capture outputs")
        lines = [line for shard in shards for line in _lines(shard / "readouts.jsonl")]
        ids = [json.loads(line)["context_id"] for line in lines]
        if len(ids) != len(set(ids)):
            raise SystemExit("duplicate contexts across shards")
        act_ids, copied = [], 0
        for shard in shards:
            for suite_dir in sorted(p for p in (shard / "acts").glob("*") if p.is_dir()):
                target = main / "acts" / suite_dir.name
                target.mkdir(parents=True, exist_ok=True)
                for path in sorted(suite_dir.glob("shard_*.pt")):
                    index = len(list(target.glob("shard_*.pt")))
                    shutil.copy2(path, target / f"shard_{index:05d}.pt")
                    copied += 1
                    import torch
                    act_ids += torch.load(path)["context_ids"]
        if sorted(act_ids) != sorted(ids):
            raise SystemExit("activation shards and readouts list different contexts")
        main.mkdir(parents=True, exist_ok=True)
        (main / "readouts.jsonl").write_text("\n".join(lines) + "\n")
        print(f"merged capture: {len(ids)} contexts, {copied} activation shards")
    elif step == "steer":
        target = main / f"{prefix}steer.jsonl"
        if target.exists():
            raise SystemExit(f"{target} exists")
        lines = [line for shard in shards for line in _lines(shard / f"{prefix}steer.jsonl")]
        keys = [(r["context_id"], r["setting"]) for r in map(json.loads, lines)]
        if len(keys) != len(set(keys)):
            raise SystemExit("duplicate context x setting across shards")
        target.write_text("\n".join(lines) + "\n")
        print(f"merged steer: {len(lines)} evaluations")
    elif step == "rollout":
        if (main / f"{prefix}rollouts.csv").exists():
            raise SystemExit(f"{main / f'{prefix}rollouts.csv'} exists")
        header, rows = None, []
        for shard in shards:
            path = shard / f"{prefix}rollouts.csv"
            if not path.exists():
                continue
            with path.open() as stream:
                reader = csv.DictReader(stream)
                if header is not None and reader.fieldnames != header:
                    raise SystemExit(f"{path}: header differs from the other shards")
                header = reader.fieldnames
                rows += list(reader)
        key = lambda r: (r["case_id"], r["condition"], r["setting"])
        keys = [key(r) for r in rows]
        if len(keys) != len(set(keys)):
            raise SystemExit("duplicate episodes across shards")
        traces = [line for shard in shards for line in _lines(shard / f"{prefix}rollout_trajectories.jsonl")]
        trace_keys = [(t["case_id"], t["condition"], t["setting"]) for t in map(json.loads, traces)]
        if sorted(trace_keys) != sorted(keys):
            raise SystemExit("trajectories and rows list different episodes")
        with (main / f"{prefix}rollouts.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
        (main / f"{prefix}rollout_trajectories.jsonl").write_text("\n".join(traces) + "\n")
        for name in ("rollout_attempts.jsonl", "rollout_errors.log"):
            lines = [line for shard in shards for line in _lines(shard / f"{prefix}{name}")]
            if lines:
                (main / f"{prefix}{name}").write_text("\n".join(lines) + "\n")
        print(f"merged rollout: {len(rows)} episodes")
    else:
        raise ValueError(step)
