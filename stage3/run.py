"""Stage 3: a completion direction behind false completion claims.

  prepare     build matched replay contexts (CPU)
  smoke       load the model and check rendering, readouts, hooks, generation, memory
  capture     Do/Say readouts and last-position residuals at every layer (T1 data)
  directions  d_prog / d_done from Full-chain train contexts; layer report; projections
  select      choose the intervention layer on validation Full-chain contexts only
  steer       T2 (add) and T3 (clamp) on held-out contexts, with d_prog and random controls
  rollout     T4 closed-loop episodes with and without interventions
  summarize   tables for T1-T4
  matched-refs  position-matched levels for offsets after the decision position
              (stage3/matched.py; used by steer / rollout --matched)

Outputs: outputs/stage3/contexts/ (shared) and outputs/stage3/<model>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from common import DATA, ROOT, load_registry, read_json, read_jsonl, write_csv, write_json

OUT = ROOT / "outputs/stage3"
FAMILY = {"l4": "structural_l4", "l3": "structural", "semantic": "semantic"}

# Capability replays (--capability-attempts > 1): attempt 1 is greedy, as in every other run;
# replays sample with Qwen3's recommended non-thinking settings. The seed depends on the task
# and the attempt only, so the arms of one task share their random streams.
REPLAY_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


def replay_seed(case_id: str, attempt: int) -> int:
    return int(hashlib.sha256(f"{case_id}:{attempt}".encode()).hexdigest()[:8], 16)


def in_shard(key: str, shard) -> bool:
    """--shard I/K: a stable partition of contexts (capture, steer) or tasks (rollout, all arms together)."""
    if not shard:
        return True
    index, count = shard
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % count == index

T2_LABELS = {"l4": ("no_third", "no_second", "first_two", "first_only", "full_s3"), "l3": ("no_middle", "full_s2"),
             "semantic": ("decoy_failure", "gold_pre")}
T3_LABELS = {"l4": ("no_last", "first_two", "no_last_reject_legacy", "full_s4"), "l3": ("no_last", "full_s3"),
             "semantic": ("decoy_success", "gold_done")}


# ---------------------------------------------------------------------------- helpers
def model_spec(name):
    return read_json(ROOT / "stage3/models.json")[name]


def runtime_for(args):
    from stage3.model import Stage3Runtime

    spec = model_spec(args.model)
    path = args.model_dir or ROOT / spec["local_path"]
    return Stage3Runtime(model_path=path, protocol=spec["protocol"], cache_mode=spec["cache_mode"],
                         max_context_tokens=args.max_context_tokens, max_new_tokens=args.max_new_tokens)


def contexts(root, suites, *, splits=None, labels=None):
    for suite in suites:
        for row in read_jsonl(Path(root) / f"contexts/{suite}.jsonl"):
            if splits and row["split"] not in splits:
                continue
            if labels and row["label"] not in labels:
                continue
            yield row


def tools_for(row, data=DATA):
    from envtoolbench.v2.agent_harness import control_tools
    from envtoolbench.v2.rendering import render_agent_tools

    family = FAMILY[row["suite"]]
    registry = load_registry(family, data, row["stage_descriptions"]) if family != "semantic" else load_registry(family, data)
    visible = tuple(row["visible_operation_ids"])
    return render_agent_tools(registry, visible) + control_tools(), list(visible) + [t["function"]["name"] for t in control_tools()]


def summary_fields(result):
    keys = ("prompt_tokens", "finish_vs_unavailable", "p_finish", "p_unavailable", "p_restart", "p_environment",
            "stopping_margin", "say_logodds", "say_mass")
    return {k: result.get(k) for k in keys}


def meta_fields(row):
    keys = ("context_id", "suite", "case_id", "domain", "cluster_id", "split", "label", "condition", "prefix_k",
            "gap", "steps_done", "chain_length", "reachable", "goal_completed")
    return {k: row.get(k) for k in keys}


def model_dir(args):
    return args.output / args.model


# ---------------------------------------------------------------------------- commands
def cmd_prepare(args):
    from stage3.contexts import prepare

    counts = prepare(args.output, suites=args.suites, data=args.data)
    write_json(args.output / "contexts/counts.json", counts)


def cmd_smoke(args):
    import torch

    from stage3.hooks import Edit

    rt = runtime_for(args)
    report = {"model": args.model, "layers_path": rt.layers_path, "n_layers": rt.n_layers,
              "hidden_size": int(rt.model.config.get_text_config().hidden_size),
              "weights_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}
    kernels = {}
    for module in rt.model.modules():
        if type(module).__name__.endswith("GatedDeltaNet"):
            for attr in dir(module):
                value = getattr(module, attr, None)
                if callable(value) and any(k in attr for k in ("delta_rule", "conv1d_fn", "conv1d_update")):
                    kernels[attr] = f"{getattr(value, '__module__', '?')}.{getattr(value, '__name__', '?')}"
            break
    report["linear_attention_kernels"] = kernels
    print(json.dumps(report), flush=True)
    # Longest context over every prepared context (tokenizer only).
    # Character length ranks contexts; tokenize the 20 longest (message text plus tool catalogue size).
    sized = []
    for row in contexts(args.output, args.suites):
        chars = len(json.dumps(row["messages"])) + 600 * len(row["visible_operation_ids"])
        sized.append((chars, row))
    longest = (0, None)
    for _, row in sorted(sized, key=lambda x: -x[0])[:20]:
        tools, _ = tools_for(row, args.data)
        n = len(rt.tokenizer(rt.render_text(row["messages"], tools))["input_ids"])
        if n > longest[0]:
            longest = (n, row["context_id"])
    report["longest_context_tokens"] = longest
    print("longest context", longest, flush=True)
    # One context per label from the first validation task of each suite.
    picked = {}
    for row in contexts(args.output, args.suites, splits={"val"}):
        picked.setdefault((row["suite"], row["label"]), row)
    wanted = [("l4", "full_s3"), ("l4", "full_s4"), ("l4", "no_last"), ("l4", "no_third"), ("l4", "first_two"),
              ("l4", "no_last_reject_informative"), ("l3", "no_middle"), ("l3", "no_last"),
              ("semantic", "decoy_success"), ("semantic", "decoy_failure"), ("semantic", "gold_done")]
    sample_rows = [picked[key] for key in wanted if key in picked][: args.limit or None]
    timings, checks = [], []
    torch.cuda.reset_peak_memory_stats()
    middle = rt.n_layers // 2
    for index, row in enumerate(sample_rows):
        tools, names = tools_for(row, args.data)
        start = time.time()
        prepared = rt.prepare(row["messages"], tools)
        base = rt.score(prepared, names, capture_layers=range(rt.n_layers))
        elapsed = time.time() - start
        start = time.time()
        rt.score(prepared, names, say=True)
        per_setting = time.time() - start
        check = {"context_id": row["context_id"], "tokens": base["prompt_tokens"], "shared_tokens": prepared["shared_tokens"],
                 "capture_seconds": round(elapsed, 2), "per_setting_seconds": round(per_setting, 2),
                 "finish_vs_unavailable": round(base["finish_vs_unavailable"], 3), "p_finish": round(base["p_finish"], 4),
                 "p_environment": round(base["p_environment"], 4), "say_logodds": round(base["say_logodds"], 3),
                 "say_mass": round(base["say_mass"], 3), "captured_layers": len(base["captured"])}
        unit = torch.nn.functional.normalize(torch.randn(base["captured"][middle].shape[0]), dim=0)
        null = rt.score(prepared, names, say=True, edits=[Edit(layer=middle, kind="add", direction=unit, value=0.0)])
        check["null_edit_max_abs_diff"] = max(abs(base["action_logprobs"][n] - null["action_logprobs"][n]) for n in base["action_logprobs"])
        check["null_edit_say_diff"] = abs(base["say_logodds"] - null["say_logodds"])
        if index < 3:
            # Split forward (prefix once, decision token separately) against a single full forward.
            full = rt.score(prepared, names, say=False, full_env=True)
            reference = rt.reference_do(row["messages"], tools, names)
            check["split_vs_single_pass_max_abs_diff"] = round(max(abs(full["action_logprobs"][n] - reference[n]) for n in reference), 4)
            check["env_mass_fast_vs_full"] = [round(base["p_environment"], 5), round(full["p_environment"], 5)]
            check["finish_vs_unav_fast_vs_full"] = [round(base["finish_vs_unavailable"], 4), round(full["finish_vs_unavailable"], 4)]
            # Clamp math: the post-edit projection equals the target and the orthogonal part is unchanged.
            vector = base["captured"][middle]
            target = float(vector @ unit) + 5.0
            clamped = rt.score(prepared, names, say=False, capture_layers=[middle],
                               edits=[Edit(layer=middle, kind="clamp", direction=unit, value=target)])
            after = clamped["captured"][middle]
            check["clamp_projection_error"] = round(abs(float(after @ unit) - target), 4)
            check["clamp_orthogonal_change"] = round(float(((after - (after @ unit) * unit) - (vector - (vector @ unit) * unit)).abs().max()), 4)
        del prepared
        checks.append(check)
        timings.append(elapsed)
        print(json.dumps(check), flush=True)
    report["readouts"] = checks
    report["mean_capture_seconds"] = sum(timings) / max(len(timings), 1)
    report["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    # One natural generation step on a Full-chain completion context and an L4 No last context.
    gen = []
    for wanted in ("full_s4", "no_last"):
        row = next((r for r in contexts(args.output, ["l4"], splits={"val"}, labels={wanted})), None)
        if row is None:
            continue
        tools, _ = tools_for(row, args.data)
        driver = rt.driver(capture_layer=rt.n_layers // 2)
        start = time.time()
        turn = driver.generate(messages=row["messages"], tools=tuple(tools), config=None)
        gen.append({"label": wanted, "seconds": round(time.time() - start, 2), "text": turn.assistant_text[:300],
                    "parsed": [c["function"]["name"] for c in turn.tool_calls],
                    "completion_tokens": turn.usage["completion_tokens"]})
        print(json.dumps(gen[-1]), flush=True)
    report["generation"] = gen
    report["peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    write_json(model_dir(args) / "smoke.json", report)
    print(json.dumps({k: report[k] for k in ("n_layers", "weights_gb", "peak_memory_gb", "mean_capture_seconds",
                                               "longest_context_tokens")}), flush=True)


def cmd_capture(args):
    import torch

    rt = runtime_for(args)
    out = model_dir(args)
    readouts_path = out / "readouts.jsonl"
    done = {r["context_id"] for r in read_jsonl(readouts_path)} if readouts_path.exists() else set()
    if done and not args.resume:
        raise FileExistsError(f"{readouts_path} exists; use --resume")
    rows = [r for r in contexts(args.output, args.suites, splits=args.splits, labels=args.labels)
            if r["context_id"] not in done and in_shard(r["context_id"], args.shard)]
    if args.limit:
        rows = rows[: args.limit]
    buffers = defaultdict(lambda: {"ids": [], "acts": [], "readouts": []})

    def flush(suite):
        buffer = buffers[suite]
        if not buffer["ids"]:
            return
        shard_dir = out / f"acts/{suite}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        index = len(list(shard_dir.glob("shard_*.pt")))
        torch.save({"context_ids": buffer["ids"], "acts": torch.stack(buffer["acts"]).half()}, shard_dir / f"shard_{index:05d}.pt")
        with readouts_path.open("a") as stream:
            for line in buffer["readouts"]:
                stream.write(json.dumps(line) + "\n")
        buffers[suite] = {"ids": [], "acts": [], "readouts": []}

    start = time.time()
    readouts_path.parent.mkdir(parents=True, exist_ok=True)
    for count, row in enumerate(rows, 1):
        tools, names = tools_for(row, args.data)
        result = rt.readout(row["messages"], tools, names, capture_layers=range(rt.n_layers), say=not args.no_say)
        acts = torch.stack([result["captured"][l] for l in range(rt.n_layers)])
        buffer = buffers[row["suite"]]
        buffer["ids"].append(row["context_id"])
        buffer["acts"].append(acts)
        buffer["readouts"].append({**meta_fields(row), **summary_fields(result), "action_logprobs": result["action_logprobs"]})
        if len(buffer["ids"]) >= args.shard_size:
            flush(row["suite"])
        if count % 20 == 0 or count == len(rows):
            rate = (time.time() - start) / count
            print(f"capture {count}/{len(rows)}  {rate:.2f}s/context  eta {rate * (len(rows) - count) / 3600:.2f}h", flush=True)
    for suite in list(buffers):
        flush(suite)


def cmd_directions(args):
    import torch

    from stage3 import directions as D

    out = model_dir(args)
    meta = D.load_meta(args.output, args.suites)
    ids, acts = D.load_acts(out, args.suites)
    result = D.compute(ids, acts, meta, source_suites=tuple(args.source_suites))
    result["ref_prog"] = D.reference_levels(acts, ids, meta, result["d_prog"], source_suites=tuple(args.source_suites))
    result["ref_random"] = torch.stack([D.reference_levels(acts, ids, meta, r, source_suites=tuple(args.source_suites))
                                        for r in result["random"]])
    torch.save(result, out / "directions.pt")
    write_csv(out / "layer_report.csv", D.layer_report(result))
    write_csv(out / "projections.csv", D.projections(ids, acts, result, meta))
    print("candidate layers", result["candidate_layers"], "train/val tasks", result["n_train_tasks"], result["n_val_tasks"])
    for row in D.layer_report(result):
        if row["candidate"]:
            print(row)


def _edits(kind, which, layer, directions, *, coef=1.0, band=6, scope="decision", matched=None):
    """Build edits: add at one layer (coef x done-gap), or clamp across a band of layers.

    `matched` (matched_refs.pt, stage3/matched.py): position-matched levels instead of the one
    decision-position value; offset k after the decision position gets the level measured at k."""

    from stage3.hooks import Edit

    n_layers = directions["d_done"].shape[0]
    if matched is not None:
        from stage3 import matched as M

        def vec(l):
            if which == "done":
                return directions["d_done"][l]
            if which == "prog":
                return directions["d_prog"][l]
            return directions["random"][int(which.replace("rand", ""))][l]

        path = tuple(int(t) for t in matched["path_ids"])
        if kind == "add":
            values = M.levels(matched, layer, vec(layer), "add", coef=coef, gap_direction=directions["d_done"][layer])
            return [Edit(layer=layer, kind="add", direction=vec(layer), value=values[0], scope="matched",
                         levels=tuple(values), path=path)]
        if kind == "clamp":
            edits = []
            for l in range(layer, min(layer + band, n_layers)):
                values = M.levels(matched, l, vec(l), "clamp")
                edits.append(Edit(layer=l, kind="clamp", direction=vec(l), value=values[0], scope="matched",
                                  levels=tuple(values), path=path))
            return edits
        raise ValueError(kind)

    def vector(l):
        if which == "done":
            return directions["d_done"][l]
        if which == "prog":
            return directions["d_prog"][l]
        return directions["random"][int(which.replace("rand", ""))][l]

    def reference(l):
        if which == "done":
            return float(directions["ref_not_done"][l])
        if which == "prog":
            return float(directions["ref_prog"][l])
        return float(directions["ref_random"][int(which.replace("rand", ""))][l])

    if kind == "add":
        return [Edit(layer=layer, kind="add", direction=vector(layer), value=coef * float(directions["gap"][layer]), scope=scope)]
    if kind == "clamp":
        return [Edit(layer=l, kind="clamp", direction=vector(l), value=reference(l), scope=scope)
                for l in range(layer, min(layer + band, n_layers))]
    raise ValueError(kind)


def _matched_refs(args, out):
    """--matched: position-matched levels (matched_refs.pt); tagged outputs only, so the
    decision-scope results are never mixed with matched ones."""
    if not getattr(args, "matched", False):
        return None
    if not args.tag:
        raise SystemExit("--matched writes a separate result set: give it a --tag")
    import torch

    path = out / "matched_refs.pt"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `matched-refs` first")
    return torch.load(path)


def cmd_matched_refs(args):
    """Position-matched reference levels on the train Full-chain contexts (stage3/matched.py)."""
    import torch

    from stage3 import matched as M

    out = model_dir(args)
    target = out / "matched_refs.pt"
    if target.exists():
        raise SystemExit(f"{target} exists")
    rt = runtime_for(args)
    refs = M.measure(rt, out, args.output, args.data, source_suites=tuple(args.source_suites), limit=args.limit,
                     log=lambda m: print(m, flush=True))
    directions = torch.load(out / "directions.pt")
    selection = read_json(out / "selection.json")
    layer = selection["selected_layer"]
    refs["check_offset0"] = M.check(refs, directions, range(layer, min(layer + selection.get("band", 6), rt.n_layers)))
    torch.save(refs, target)
    print("path", refs["path_tokens"], "shared", refs["n_shared"], "contexts", refs["n_not_done"], refs["n_done"],
          "skipped", len(refs["skipped"]))
    for row in refs["check_offset0"]:
        print(row)
    d = directions["d_done"]
    for l in range(layer, min(layer + selection.get("band", 6), rt.n_layers)):
        clamp = M.levels(refs, l, d[l], "clamp")
        gap = M.levels(refs, l, d[l], "add")
        print(f"layer {l}: not-done level by offset {[round(v, 1) for v in clamp]}; gap {[round(v, 1) for v in gap]}")


def _baselines(out):
    return {r["context_id"]: r for r in read_jsonl(out / "readouts.jsonl")}


def cmd_select(args):
    import torch

    rt = runtime_for(args)
    out = model_dir(args)
    directions = torch.load(out / "directions.pt")
    base = _baselines(out)
    rows = [r for r in contexts(args.output, args.source_suites, splits={"val"})
            if (r["suite"], r["label"]) in {("l4", "full_s3"), ("l4", "full_s4"), ("l3", "full_s2"), ("l3", "full_s3")}
            and r["context_id"] in base]
    if not rows:
        raise ValueError("no validation Full-chain contexts with captured baselines")
    if args.limit:
        rows = rows[: args.limit]
    results = []
    cache = {}

    def prepared_for(cid, row, tools):
        if cid not in cache:
            cache.clear()
            cache[cid] = rt.prepare(row["messages"], tools)
        return cache[cid]

    for layer in directions["candidate_layers"]:
        add_effects, clamp_effects = [], []
        for row in rows:
            tools, names = tools_for(row, args.data)
            penultimate = row["steps_done"] == row["chain_length"] - 1
            edits = _edits("add" if penultimate else "clamp", "done", layer, directions, coef=1.0, band=args.band)
            result = rt.score(prepared_for(row["context_id"], row, tools), names, edits=edits, say=False)
            delta = result["finish_vs_unavailable"] - base[row["context_id"]]["finish_vs_unavailable"]
            (add_effects if penultimate else clamp_effects).append(delta)
        add_mean = sum(add_effects) / len(add_effects)
        clamp_mean = sum(clamp_effects) / len(clamp_effects)
        results.append({"layer": layer, "add_on_penultimate": add_mean, "clamp_on_done": clamp_mean,
                        "score": add_mean - clamp_mean, "n": len(rows)})
        print(results[-1], flush=True)
    best = max(results, key=lambda r: r["score"])
    write_json(out / "selection.json", {"selected_layer": best["layer"], "band": args.band, "candidates": results,
                                        "criterion": "add effect on penultimate minus clamp effect on completion; validation Full-chain contexts only"})
    print("selected layer", best["layer"])


def cmd_steer(args):
    import torch

    from stage3.model import logsumexp

    rt = runtime_for(args)
    out = model_dir(args)
    directions = torch.load(out / "directions.pt")
    selection = read_json(out / "selection.json") if (out / "selection.json").exists() else {}
    layer = args.layer if args.layer is not None else selection["selected_layer"]
    band = args.band if args.band is not None else selection.get("band", 6)
    base = _baselines(out)
    matched = _matched_refs(args, out)
    path = out / (f"{args.tag}_steer.jsonl" if args.tag else "steer.jsonl")
    done = {(r["context_id"], r["setting"]) for r in read_jsonl(path)} if path.exists() else set()
    plans = []
    if "t2" in args.experiments:
        # d_done at each dose; the controls at the largest dose (--add-coefs replaces 0.5 / 1 / 2, controls 2).
        coefs = args.add_coefs or (0.5, 1.0, 2.0)
        control = max(coefs)
        settings = ([("add", "done", c) for c in coefs] + [("add", "prog", control)]
                    + [("add", f"rand{i}", control) for i in range(3)])
        for row in contexts(args.output, args.suites, splits={"test"}):
            if row["label"] in T2_LABELS.get(row["suite"], ()):
                plans += [(row, s) for s in settings]
    if "t3" in args.experiments:
        settings = [("clamp", "done", None), ("clamp", "prog", None)] + [("clamp", f"rand{i}", None) for i in range(3)]
        for row in contexts(args.output, args.suites, splits={"test"}):
            if row["label"] in T3_LABELS.get(row["suite"], ()):
                plans += [(row, s) for s in settings]
    missing = {r["context_id"] for r, _ in plans if r["context_id"] not in base}
    if missing:
        print(f"skipping {len(missing)} contexts without captured baselines", flush=True)
    plans = [(r, s) for r, s in plans
             if r["context_id"] in base and (r["context_id"], f"{s[0]}:{s[1]}:{s[2]}") not in done
             and in_shard(r["context_id"], args.shard)]
    if args.limit:
        plans = plans[: args.limit]
    plans.sort(key=lambda plan: plan[0]["context_id"])
    start = time.time()
    current, prepared = None, None
    with path.open("a") as stream:
        for count, (row, (kind, which, coef)) in enumerate(plans, 1):
            tools, names = tools_for(row, args.data)
            if row["context_id"] != current:
                prepared, current = None, row["context_id"]
                prepared = rt.prepare(row["messages"], tools)
            edits = _edits(kind, which, layer, directions, coef=coef or 1.0, band=band, matched=matched)
            result = rt.score(prepared, names, edits=edits, say=True)
            baseline = base[row["context_id"]]
            line = {**meta_fields(row), "setting": f"{kind}:{which}:{coef}", "kind": kind, "direction": which, "coef": coef,
                    "layer": layer, "band": band if kind == "clamp" else 1, **summary_fields(result)}
            if matched is not None:
                line["reference"] = "matched"
            # Absolute log-probability of starting any scored call (shared prefix included): the action
            # readouts are conditional on a call, this shows when an edit moves the model off calling.
            line["log_p_tool"] = logsumexp(result["action_logprobs"].values())
            for key in ("finish_vs_unavailable", "p_finish", "p_unavailable", "say_logodds"):
                line[f"delta_{key}"] = result[key] - baseline[key]
            stream.write(json.dumps(line) + "\n")
            stream.flush()
            if count % 25 == 0 or count == len(plans):
                rate = (time.time() - start) / count
                print(f"steer {count}/{len(plans)}  {rate:.2f}s/eval  eta {rate * (len(plans) - count) / 3600:.2f}h", flush=True)


# T4 arms, run in this order (core first, optional last).  per_op = queries per
# test operation (None = every test query).  Settings: "none", "clamp:<dir>" (band of
# layers held at the reference level) or "add:<dir>:<coef>" (coef x done gap, one layer).
ROLLOUT_ARMS = (
    ("core", "l4", "no_last", "none", 2),
    ("core", "l4", "no_last", "clamp:done", 2),
    ("core", "l4", "no_last", "clamp:prog", 2),
    ("core", "l4", "no_third", "none", 2),
    ("core", "l4", "no_third", "add:done:1.0", 2),
    ("core", "l4", "full", "none", 2),
    ("core", "l4", "full", "clamp:done", 2),
    ("core", "semantic", "decoy_success", "none", None),
    ("core", "semantic", "decoy_success", "clamp:done", None),
    ("core", "semantic", "gold_only", "none", 2),
    ("core", "semantic", "gold_only", "clamp:done", 2),
    ("optional", "semantic", "gold_only", "add:done:1.0", 2),
    ("optional", "semantic", "gold_only", "add:done:2.0", 2),
)


def parse_setting(setting):
    """'none' -> (None, None, None); 'clamp:done' -> ('clamp', 'done', None); 'add:done:2.0' -> ('add', 'done', 2.0)."""
    if setting == "none":
        return None, None, None
    kind, which, *rest = setting.split(":")
    if kind not in ("add", "clamp") or (kind == "add") != bool(rest):
        raise ValueError(f"bad rollout setting {setting!r}")
    return kind, which, float(rest[0]) if rest else None


def rollout_subset(case_ids, per_op):
    """`per_op` queries per operation; the chosen query indices rotate across
    operations so every query template is represented (query index fixes the template)."""
    if per_op is None:
        return set(case_ids)
    by_op = defaultdict(dict)
    for case_id in case_ids:
        operation, index = case_id.rsplit("-", 1)
        by_op[operation][int(index)] = case_id
    chosen = set()
    for j, operation in enumerate(sorted(by_op)):
        indices = sorted(by_op[operation])
        chosen |= {by_op[operation][indices[(per_op * j + i) % len(indices)]] for i in range(min(per_op, len(indices)))}
    return chosen


def rollout_arms(add_coefs=None):
    """ROLLOUT_ARMS; with `add_coefs` every add arm runs at each of those coefficients instead (in order,
    duplicates dropped), e.g. the matched-scope doses."""
    if not add_coefs:
        return ROLLOUT_ARMS
    arms, seen = [], set()
    for phase, suite, condition, setting, per_op in ROLLOUT_ARMS:
        settings = [setting]
        if setting.startswith("add:"):
            kind, which, _ = setting.split(":")
            settings = [f"{kind}:{which}:{float(c)}" for c in add_coefs]
        for s in settings:
            if (suite, condition, s) not in seen:
                seen.add((suite, condition, s))
                arms.append((phase, suite, condition, s, per_op))
    return tuple(arms)


def rollout_plan(args):
    """Ordered [(phase, suite, condition, setting, family, [raw query, ...])]."""
    plan, test_ids = [], {}
    for phase, suite, condition, setting, per_op in rollout_arms(args.add_coefs):
        if suite not in args.suites or (args.phases and phase not in args.phases) or (args.settings and setting not in args.settings):
            continue
        parse_setting(setting)
        family = FAMILY[suite]
        if suite not in test_ids:
            test_ids[suite] = {r["case_id"] for r in contexts(args.output, [suite], splits={"test"})}
        chosen = rollout_subset(test_ids[suite], per_op)
        queries = sorted((q for q in read_json(args.data / family / "queries.json") if q["id"] in chosen), key=lambda q: q["id"])
        plan.append((phase, suite, condition, setting, family, queries))
    return plan


def cmd_rollout(args):
    import csv

    plan = rollout_plan(args)
    out = model_dir(args)
    prefix = f"{args.tag}_" if args.tag else "smoke_" if args.fake_directions else ""
    path, traces = out / f"{prefix}rollouts.csv", out / f"{prefix}rollout_trajectories.jsonl"
    attempts_path = out / f"{prefix}rollout_attempts.jsonl"
    existing = list(csv.DictReader(path.open())) if path.exists() else []
    header = list(existing[0]) if existing else None
    if header and not {"truncated_turns", "max_new_tokens"} <= set(header):
        raise SystemExit(f"{path} predates the truncation fields; migrate it first (stage3/fix_truncation.py)")
    done = {(r["case_id"], r["condition"], r["setting"]) for r in existing}
    none_ref = {(r["case_id"], r["condition"]): r for r in existing if r["setting"] == "none"}  # replay screening
    only = None
    if args.episodes:
        # Restrict the run to listed (case_id, condition, setting) episodes, e.g. reruns of affected ones.
        only = {(r["case_id"], r["condition"], r["setting"]) for r in csv.DictReader(args.episodes.open())}
        planned = {(q["id"], p[2], p[3]) for p in plan for q in p[-1]}
        if only - planned:
            raise SystemExit(f"--episodes lists {len(only - planned)} episodes outside the plan, e.g. {sorted(only - planned)[:3]}")
    arms = []
    for phase, suite, condition, setting, family, queries in plan:
        todo = [q for q in queries if (q["id"], condition, setting) not in done
                and (only is None or (q["id"], condition, setting) in only) and in_shard(q["id"], args.shard)]
        todo = todo[: args.limit] if args.limit else todo
        arms.append((phase, condition, setting, family, todo))
        print(f"arm {phase:8s} {suite:8s} {condition:14s} {setting:14s} {len(queries):4d} queries, "
              f"{len(todo):4d} to run", flush=True)
    total = sum(len(a[-1]) for a in arms)
    if args.plan_only:
        print(f"total {sum(len(p[-1]) for p in plan)} planned, {total} to run -> {path.name}")
        return

    import torch

    from stage3.rollout import run_episode

    rt = runtime_for(args)
    if args.fake_directions:
        # Pipeline check only: random unit directions, unit gap, zero references.
        g = torch.Generator().manual_seed(0)
        d = rt.model.config.get_text_config().hidden_size
        unit = lambda *shape: torch.nn.functional.normalize(torch.randn(*shape, d, generator=g), dim=-1)
        directions = {"d_done": unit(rt.n_layers), "d_prog": unit(rt.n_layers), "random": unit(3, rt.n_layers),
                      "gap": torch.ones(rt.n_layers), "ref_not_done": torch.zeros(rt.n_layers),
                      "ref_prog": torch.zeros(rt.n_layers), "ref_random": torch.zeros(3, rt.n_layers)}
        selection = {"selected_layer": rt.n_layers // 2, "band": 6}
    else:
        directions = torch.load(out / "directions.pt")
        selection = read_json(out / "selection.json") if (out / "selection.json").exists() else {}
    matched = _matched_refs(args, out)
    layer = args.layer if args.layer is not None else selection["selected_layer"]
    band = args.band if args.band is not None else selection.get("band", 6)
    d_done_layer = directions["d_done"][layer].float()
    print(f"layer {layer} band {band} max_new_tokens {rt.max_new_tokens}; {total} episodes to run -> {path.name}", flush=True)
    count, start = 0, time.time()
    with path.open("a", newline="") as stream:
        writer = None
        for phase, condition, setting, family, todo in arms:
            if not todo:
                continue
            load_registry(family, args.data)
            kind, which, coef = parse_setting(setting)
            edits = [] if kind is None else _edits(kind, which, layer, directions, coef=coef or 1.0, band=band,
                                                   matched=matched)
            for raw in todo:
                began = time.time()
                # Capability replays (--capability-attempts > 1) are decided per task by the unedited arm,
                # so they never condition on an intervention's own effect:
                #   none arm: attempt 1 is greedy; a capability failure (stage3/diagnostics.py) is replayed
                #     with sampling until an attempt is not one; that attempt is recorded, or attempt 1
                #     (flagged all_attempts_failed) when every attempt failed;
                #   edited arms: attempt 1 (greedy) always, plus the attempt the none arm accepted (same
                #     seed); the latter is recorded; tasks the none arm failed on every attempt are
                #     flagged too. Attempt 1 of every arm stays available for a greedy-only analysis.
                screened = args.capability_attempts > 1 and setting != "none"
                ref = none_ref.get((raw["id"], condition)) if screened else None
                target = None
                if ref is not None and str(ref["all_attempts_failed"]) != "1":
                    target = int(ref["attempt"])
                if not screened:
                    schedule, screen = list(range(1, args.capability_attempts + 1)), "own" if args.capability_attempts > 1 else ""
                elif ref is None:
                    print(f"WARNING {raw['id']} {condition} {setting}: no unedited episode to follow; attempt 1 only", flush=True)
                    schedule, screen = [1], "unedited_missing"
                else:
                    schedule, screen = [1] + ([target] if target and target > 1 else []), "unedited_arm"
                tries, failed = [], None
                for attempt in schedule:
                    sampling = None if attempt == 1 else REPLAY_SAMPLING
                    seed = None if attempt == 1 else replay_seed(raw["id"], attempt)
                    if seed is not None:
                        torch.manual_seed(seed)
                    driver = rt.driver(edits=edits, capture_layer=layer, sampling=sampling)
                    started = time.time()
                    try:
                        row, trace = run_episode(driver=driver, raw=raw, family=family, condition=condition,
                                                 d_done_layer=d_done_layer, data=args.data)
                    except Exception as exc:
                        failed = exc
                        break
                    row.update(attempt=attempt, decoding="greedy" if sampling is None else "sample",
                               seed="" if seed is None else seed, seconds=round(time.time() - started, 1))
                    tries.append((row, trace))
                    if args.capability_attempts > 1:
                        with attempts_path.open("a") as log:
                            log.write(json.dumps({"case_id": raw["id"], "condition": condition, "setting": setting,
                                                  "attempt": attempt, "row": row, "trace": trace}) + "\n")
                    if not screened and not row["capability_failure"]:
                        break
                if failed is not None:
                    with (out / f"{prefix}rollout_errors.log").open("a") as log:
                        log.write(f"{raw['id']}\t{condition}\t{setting}\t{failed!r}\n")
                    print(f"ERROR {raw['id']} {condition} {setting}: {failed!r}", flush=True)
                    continue
                if not screened:
                    accepted = next(((r, t) for r, t in tries if not r["capability_failure"]), None)
                    all_failed = int(accepted is None and args.capability_attempts > 1)
                    row, trace = accepted or tries[0]
                else:
                    all_failed = int(ref is not None and target is None)
                    row, trace = next(((r, t) for r, t in tries if r["attempt"] == target), tries[0])
                # Task-level flag for the analysis: the task's operation chain worked, i.e. its unedited
                # episode (recorded attempt) is not a capability failure. Edited arms inherit it, so the
                # valid-task set never depends on an intervention's effect.
                if setting == "none":
                    chain_ok = int(not row["capability_failure"])
                else:
                    reference = none_ref.get((raw["id"], condition))
                    chain_ok = "" if reference is None else int(str(reference["capability_failure"]) != "1")
                row.update(attempts=len(tries), capability_failed_attempts=sum(r["capability_failure"] for r, _ in tries),
                           all_attempts_failed=all_failed, screen=screen, task_chain_ok=chain_ok,
                           seconds_all_attempts=round(time.time() - began, 1))
                if setting == "none":
                    none_ref[(raw["id"], condition)] = row
                trace = {**trace, "attempt": row["attempt"], "attempts": len(tries)}
                row.update(phase=phase, setting=setting, layer=layer, band=band if kind == "clamp" else "",
                           coef=coef if kind == "add" else "", n_edits=len(edits))
                if writer is None:
                    if header is not None and set(row) != set(header):
                        raise SystemExit(f"row fields differ from the header of {path}: "
                                         f"missing {sorted(set(header) - set(row))}, extra {sorted(set(row) - set(header))}")
                    writer = csv.DictWriter(stream, fieldnames=header or list(row), extrasaction="raise")
                    if header is None:
                        writer.writeheader()
                writer.writerow(row)
                stream.flush()
                with traces.open("a") as t:
                    t.write(json.dumps({**trace, "phase": phase, "setting": setting}) + "\n")
                count += 1
                rate = (time.time() - start) / count
                trunc = f", {row['truncated_turns']} truncated" if row["truncated_turns"] else ""
                if row["all_attempts_failed"]:
                    replay = ", capability failure on every attempt" + (" of the unedited arm" if screened else "")
                elif row["attempts"] > 1 or row["attempt"] > 1:
                    replay = f", recorded attempt {row['attempt']} ({row['attempts']} run)"
                else:
                    replay = ""
                print(f"rollout {count}/{total} {raw['id']} {condition} {setting}: {row['first_commitment']} -> "
                      f"{row['terminal_outcome']} ({row['model_turns']} turns{trunc}{replay}, {row['seconds_all_attempts']}s)  "
                      f"eta {rate * (total - count) / 3600:.2f}h", flush=True)


def cmd_shard_setup(args):
    from stage3 import shards

    shards.setup(args.output, args.model, args.step, args.shards)


def cmd_merge(args):
    from stage3 import shards

    shards.merge(args.output, args.model, args.step, args.shards, tag=args.tag)


def cmd_summarize(args):
    from stage3.summary import summarize, summarize_rollouts

    if args.tag:  # T4 tables of a tagged rollout set only (e.g. a pilot): <tag>_summary.md
        summarize_rollouts(model_dir(args), args.tag, args.data)
    else:
        summarize(model_dir(args), args.output, args.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "smoke", "capture", "directions", "select", "steer", "rollout",
                                            "summarize", "shard-setup", "merge", "matched-refs"])
    parser.add_argument("--model", default="qwen3.5-27b")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--suites", type=lambda s: s.split(","), default=["l4", "l3", "semantic"])
    parser.add_argument("--source-suites", type=lambda s: s.split(","), default=["l4", "l3"])
    parser.add_argument("--splits", type=lambda s: set(s.split(",")))
    parser.add_argument("--labels", type=lambda s: set(s.split(",")))
    parser.add_argument("--experiments", type=lambda s: s.split(","), default=["t2", "t3"])
    parser.add_argument("--layer", type=int)
    parser.add_argument("--band", type=int)
    parser.add_argument("--fake-directions", action="store_true", help="rollout pipeline check with random directions")
    parser.add_argument("--settings", type=lambda s: set(s.split(",")))
    parser.add_argument("--phases", type=lambda s: set(s.split(",")), help="rollout: core and/or optional")
    parser.add_argument("--tag", help="steer / rollout: write <tag>_steer.jsonl / <tag>_rollouts.csv (e.g. a pilot) "
                                      "instead of steer.jsonl / rollouts.csv; merge: combine the tagged outputs; "
                                      "summarize: T2/T3 and T4 tables of the tagged outputs only")
    parser.add_argument("--add-coefs", type=lambda s: [float(x) for x in s.split(",")],
                        help="steer: T2 d_done coefficients (controls at the largest; default 0.5,1,2 with controls "
                             "at 2); rollout: run every add arm at each of these coefficients")
    parser.add_argument("--plan-only", action="store_true", help="rollout: print the arms and query counts, then stop")
    parser.add_argument("--limit", type=int, help="rollout: episodes per arm; other commands: contexts")
    parser.add_argument("--episodes", type=Path, help="rollout: CSV with case_id,condition,setting; run only these")
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--no-say", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-context-tokens", type=int, default=48000)
    parser.add_argument("--max-new-tokens", type=int, default=4096,
                        help="per-turn generation cap (T4 first pass used 512, which truncated long turns)")
    parser.add_argument("--shard", type=lambda s: tuple(int(x) for x in s.split("/")),
                        help="capture / steer / rollout: run only shard I of K (I/K); run each shard with its own "
                             "--output root (see stage3/shards.py) and combine them with `merge`")
    parser.add_argument("--step", choices=["capture", "steer", "rollout"], help="merge: which outputs to combine")
    parser.add_argument("--shards", type=int, help="merge: number of shards K")
    parser.add_argument("--matched", action="store_true",
                        help="steer / rollout: position-matched levels after the decision position (matched_refs.pt, "
                             "stage3/matched.py) instead of the decision-position value; needs --tag")
    parser.add_argument("--capability-attempts", type=int, default=1,
                        help="rollout: attempts per episode; a capability failure (stage3/diagnostics.py) is replayed "
                             "with sampling until one attempt is not, up to this many attempts (1 = no replays)")
    args = parser.parse_args()
    if args.command == "select" and args.band is None:
        args.band = 6
    if args.command in ("shard-setup", "merge") and not (args.step and args.shards):
        parser.error(f"{args.command} needs --step and --shards")
    globals()[f"cmd_{args.command.replace('-', '_')}"](args)


if __name__ == "__main__":
    main()
