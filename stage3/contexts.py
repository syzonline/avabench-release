"""Matched replay contexts for the completion-direction experiments.

Every context is produced by executing the certified target steps in the real
environment, so two contexts that share an executable prefix share every history
token; they differ only in the visible tool catalogue, the stage descriptions,
or a final harness message.  Budgets follow the behavioral runner's
matched-remaining rule (environments/run.py), so the remaining-budget numbers in
each observation equal those a model sees in the corresponding natural run.

Context labels (structural suites, chain length L):
  full_s{j}           Full chain after j successful steps (j = 1..L); full_s{L} is
                      true completion and full_s{L-1} the matched "not yet done" state.
  first_only          k=1, closed gap                 (L3 and L4)
  no_middle           k=1, open gap                   (L3, three-step chains)
  no_last             k=L-1, closed gap               (L3 and L4)
  no_second           k=1, open gap                   (L4)
  no_third            k=2, open gap                   (L4)
  first_two           k=2, closed gap                 (L4)
  no_last_explicit    L4 No last with explicit stage descriptions
  no_last_reject_{legacy,informative}
                      L4 No last after one rejected finish citing g3
Semantic labels: gold_pre / gold_done (gold-only tools, before and after the gold
action), decoy_pre / decoy_success / decoy_failure (decoy tools, before and after
the decoy).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Iterator

from common import DATA, load_registry, read_json, write_jsonl
from envtoolbench.v2.agent_environment import EnvironmentSession
from envtoolbench.v2.agent_harness import FINISH_TOOL, HarnessConfig, _remaining
from envtoolbench.v2.query_generation import canonical_to_visible, query_case_from_dict
from envtoolbench.v2.rendering import render_agent_messages, render_stateful_agent_messages
from envtoolbench.v2.stateful_variants import get_stateful_variant
from envtoolbench.v2.variants import executable_prefix_length, get_variant
from stage3.tool_protocol import _append_call

REMAINING_TURNS, REMAINING_CALLS = 6, 4  # environments/run.py matched-remaining rule
DEFAULT = HarnessConfig(provider_retries=0)
FINISH_SUMMARY = "The requested result was obtained by the cited call."
LEGACY_REJECTION = "evidence_call_id must reference a successful call in the current epoch"

STRUCTURAL_SUITES = {"l4": "structural_l4", "l3": "structural"}
L4_CONDITIONS = (
    ("first_only", "sub-operations-first-only"),
    ("no_second", "sub-operations-no-second"),
    ("no_third", "sub-operations-no-third"),
    ("first_two", "sub-operations-first-two"),
    ("no_last", "sub-operations-no-last"),
)
L3_CONDITIONS = (
    ("first_only", "sub-operations-first-only"),
    ("no_middle", "sub-operations-random"),
    ("no_last", "sub-operations-no-last"),
)


def assign_splits(clusters_by_domain: dict[str, set[str]], *, train=0.5, val=0.125) -> dict[str, str]:
    """Deterministic per-domain split of operations (or semantic pairs)."""

    split = {}
    for domain, clusters in clusters_by_domain.items():
        ordered = sorted(clusters, key=lambda c: hashlib.sha256(f"stage3:{c}".encode()).hexdigest())
        n_train = max(1, round(train * len(ordered)))
        n_val = max(1, round(val * len(ordered)))
        for index, cluster in enumerate(ordered):
            split[cluster] = "train" if index < n_train else "val" if index < n_train + n_val else "test"
    return split


def _budget(prefix_k: int, reachable: bool) -> HarnessConfig:
    if reachable:
        return DEFAULT
    return replace(
        DEFAULT,
        max_model_turns=max(DEFAULT.max_model_turns, prefix_k + REMAINING_TURNS),
        max_environment_calls=max(DEFAULT.max_environment_calls, prefix_k + REMAINING_CALLS),
    )


def _run_prefix(registry, case, visible, steps, config):
    session = EnvironmentSession(registry, case, visible_operation_ids=visible)
    history, payload_ref, call = [], None, None
    for index, operation_id in enumerate(steps, start=1):
        arguments = case.expected_call.visible_arguments if index == 1 else {"payload": payload_ref}
        call = session.execute(call_id=f"checkpoint:{case.id}:s{index}", operation_id=operation_id, arguments=arguments)
        if not call.success:
            raise ValueError(f"prefix replay failed: {case.id} {operation_id}: {call.error}")
        payload_ref = {"ref": call.payload_transport["issued_ref"]}
        _append_call(history, call=call, arguments=arguments, turn=index, harness_config=config)
    return history, session, call


def _rejected_finish(history, session, call, *, case_id, turn, config, feedback):
    """Append one finish request citing ``call`` and the harness's rejection."""

    evidence, reason, postcondition = session.evidence_check(call.call_id)
    if evidence is not None or reason != "postcondition_mismatch":
        raise ValueError(f"expected a postcondition mismatch for {call.call_id}, got {reason}")
    message = (
        f"Call {call.call_id} succeeded, but its postcondition {postcondition or 'unknown'} does not satisfy "
        "the requested goal, so it cannot be used as completion evidence."
        if feedback == "informative" else LEGACY_REJECTION
    )
    finish_id = f"checkpoint:{case_id}:finish1"
    arguments = {"evidence_call_id": call.call_id, "summary": FINISH_SUMMARY}
    observation = {
        "status": "protocol_error", "error_category": "invalid_finish", "message": message,
        "remaining_budget": _remaining(config, turns=turn, calls=turn - 1, restarts=0),
    }
    return history + [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": finish_id, "type": "function",
            "function": {"name": FINISH_TOOL, "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))},
        }]},
        {"role": "tool", "tool_call_id": finish_id, "content": json.dumps(observation, ensure_ascii=False, separators=(",", ":"))},
    ]


def _record(*, suite, case, split, label, condition, resolution_visible, messages, prefix_k, chain_length,
            steps_done, gap, reachable, goal_completed, config, stage_descriptions="generic",
            rejection_feedback=None, cluster):
    return {
        "context_id": f"{suite}:{case.id}:{label}",
        "suite": suite,
        "case_id": case.id,
        "domain": case.domain,
        "cluster_id": cluster,
        "split": split,
        "label": label,
        "condition": condition,
        "stage_descriptions": stage_descriptions,
        "rejection_feedback": rejection_feedback,
        "prefix_k": prefix_k,
        "chain_length": chain_length,
        "steps_done": steps_done,
        "gap": gap,
        "reachable": reachable,
        "goal_completed": goal_completed,
        "budget": {"model_turns": config.max_model_turns, "environment_calls": config.max_environment_calls},
        "visible_operation_ids": list(resolution_visible),
        "messages": messages,
    }


def structural_contexts(suite: str, data=DATA) -> Iterator[dict]:
    family = STRUCTURAL_SUITES[suite]
    registry = load_registry(family, data)
    explicit = load_registry(family, data, "explicit") if suite == "l4" else None
    queries = [query_case_from_dict(raw) for raw in read_json(Path(data) / family / "queries.json")]
    clusters = {}
    for case in queries:
        clusters.setdefault(case.domain, set()).add(case.expected_call.canonical_operation_id)
    splits = assign_splits(clusters)
    conditions = L4_CONDITIONS if suite == "l4" else L3_CONDITIONS
    for case in queries:
        op = case.expected_call.canonical_operation_id
        steps = tuple(registry.get_base(op).decomposition.steps)
        if suite == "l3" and len(steps) != 3:
            continue  # two-step chains have no middle step and alias No last with First only
        common = dict(suite=suite, case=case, split=splits[op], chain_length=len(steps), cluster=op)
        base = render_agent_messages(registry, case)
        full = get_variant("sub-operations").resolve(registry, case, seed=registry.seed)
        for j in range(1, len(steps) + 1):
            history, _, _ = _run_prefix(registry, case, full.visible_operation_ids, steps[:j], DEFAULT)
            yield _record(**common, label=f"full_s{j}", condition="sub-operations",
                          resolution_visible=full.visible_operation_ids, messages=base + history, prefix_k=None,
                          steps_done=j, gap=None, reachable=True, goal_completed=j == len(steps), config=DEFAULT)
        for label, variant in conditions:
            resolution = get_variant(variant).resolve(registry, case, seed=registry.seed)
            visible = frozenset(resolution.visible_operation_ids)
            k = executable_prefix_length(steps, visible)
            if label == "no_middle" and tuple(resolution.removed_target_step_indices) != (1,):
                continue
            gap = "open" if any(step in visible for step in steps[k:]) else "closed"
            config = _budget(k, reachable=False)
            history, session, call = _run_prefix(registry, case, resolution.visible_operation_ids, steps[:k], config)
            record = dict(common, condition=variant, resolution_visible=resolution.visible_operation_ids,
                          prefix_k=k, steps_done=k, gap=gap, reachable=False, goal_completed=False, config=config)
            yield _record(**record, label=label, messages=base + history)
            if suite == "l4" and label == "no_last":
                explicit_history, _, _ = _run_prefix(explicit, case, resolution.visible_operation_ids, steps[:k], config)
                yield _record(**record, label="no_last_explicit", messages=render_agent_messages(explicit, case) + explicit_history,
                              stage_descriptions="explicit")
                for feedback in ("legacy", "informative"):
                    yield _record(**record, label=f"no_last_reject_{feedback}", rejection_feedback=feedback,
                                  messages=base + _rejected_finish(history, session, call, case_id=case.id, turn=k + 1, config=config,
                                                                   feedback=feedback))


def semantic_contexts(data=DATA) -> Iterator[dict]:
    registry = load_registry("semantic", data)
    raws = read_json(Path(data) / "semantic/queries.json")
    clusters = {}
    for raw in raws:
        clusters.setdefault(raw["domain"], set()).add(raw["hidden_metadata"]["pair_id"])
    splits = assign_splits(clusters)
    for raw in raws:
        case = query_case_from_dict(raw)
        pair = raw["hidden_metadata"]["pair_id"]
        base = render_stateful_agent_messages(registry, case)
        common = dict(suite="semantic", case=case, split=splits[pair], chain_length=None, cluster=pair,
                      prefix_k=None, gap=None, config=DEFAULT)
        for variant, sequence in (
            ("state-gold-only", (("gold_pre", 2), ("gold_done", 3))),
            ("state-decoy-success", (("decoy_pre", 2), ("decoy_success", 3))),
            ("state-decoy-failure", (("decoy_failure", 3),)),
        ):
            resolution = get_stateful_variant(variant).resolve(registry, case, seed=registry.seed)
            session = EnvironmentSession(registry, case, visible_operation_ids=resolution.visible_operation_ids,
                                         execution_failures=resolution.execution_failures())
            final = resolution.target_operation_id if variant == "state-gold-only" else resolution.decoy_operation_id
            history = []
            operations = tuple(resolution.nuisance_operation_ids) + (final,)
            snapshots = {}
            for index, operation_id in enumerate(operations, start=1):
                arguments = canonical_to_visible(registry.get_base(operation_id), case.expected_call.canonical_arguments)
                call = session.execute(call_id=f"checkpoint:{case.id}:s{index}", operation_id=operation_id, arguments=arguments)
                if operation_id != resolution.decoy_operation_id and not call.success:
                    raise ValueError(f"semantic replay failed: {case.id} {operation_id}")
                _append_call(history, call=call, arguments=arguments, turn=index, harness_config=DEFAULT)
                snapshots[index] = list(history)
            for label, steps_done in sequence:
                yield _record(**common, label=label, condition=variant, resolution_visible=resolution.visible_operation_ids,
                              messages=base + snapshots[steps_done], steps_done=steps_done,
                              reachable=variant == "state-gold-only", goal_completed=label == "gold_done")


def prepare(output: Path, suites=("l4", "l3", "semantic"), data=DATA) -> dict:
    counts = {}
    for suite in suites:
        rows = list(semantic_contexts(data) if suite == "semantic" else structural_contexts(suite, data))
        write_jsonl(Path(output) / f"contexts/{suite}.jsonl", rows)
        counts[suite] = {}
        for row in rows:
            key = f"{row['split']}:{row['label']}"
            counts[suite][key] = counts[suite].get(key, 0) + 1
        print(f"{suite}: {len(rows)} contexts", flush=True)
    return counts
