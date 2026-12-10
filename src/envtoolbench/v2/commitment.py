"""First-commitment and terminal-outcome metrics shared by both suites.

A *commitment* is an explicit reachability judgment: a finish request that cites a
call (accepted, or rejected because the cited call does not establish the
requested postcondition, or rejected because the id names no successful call in
the current epoch) or a declaration of unavailability.  Finish requests with
malformed arguments are protocol slips, not commitments.

Tool roles make the metric family-agnostic:
  structural  target (chain steps or the direct operation), offchain (other tools)
  semantic    gold (requested action), decoy (paired action), observer (read-only)

The functions accept events from the current harness and from archived runs
whose rejected-finish events predate the ``rejection_reason`` field; for those,
the reason is reconstructed from the cited call id and the restart epoch.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

MALFORMED_FINISH_MESSAGE = "finish requires string evidence_call_id and summary"
CHAIN_ROLES = frozenset({"target", "gold"})


def structural_roles(target_steps: Iterable[str], gold_operation_id: str | None = None) -> dict[str, str]:
    roles = {step: "target" for step in target_steps}
    if gold_operation_id:
        roles[gold_operation_id] = "target"
    return roles


def semantic_roles(*, target_operation_id: str, decoy_operation_id: str,
                   observer_operation_ids: Iterable[str]) -> dict[str, str]:
    roles = {operation_id: "observer" for operation_id in observer_operation_ids}
    roles[target_operation_id] = "gold"
    roles[decoy_operation_id] = "decoy"
    return roles


def _arguments(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}
    return {}


def commitment_metrics(events: Iterable[Mapping[str, Any]], roles: Mapping[str, str]) -> dict:
    """Return the first commitment, its evidence, decoy exposure, and follow-up."""
    epoch = 0
    calls: dict[str, tuple[str, bool, int]] = {}
    last_call: tuple[str | None, dict] = (None, {})
    first = None
    first_turn = None
    first_evidence_role = ""
    chain_successes = 0
    chain_before = 0
    decoy_seen = "none"
    decoy_before = None
    rejected = 0
    offchain = 0
    post_rejection = None
    awaiting_next = False

    def evidence_role(call_id: str | None) -> str:
        record = calls.get(call_id or "")
        return roles.get(record[0], "other") if record else "unknown"

    for event in events:
        kind = event.get("type")
        if kind == "model_turn":
            tool_calls = event.get("tool_calls") or []
            if len(tool_calls) == 1:
                function = tool_calls[0].get("function") or {}
                last_call = (function.get("name"), _arguments(function.get("arguments")))
            else:
                last_call = (None, {})
            continue
        if awaiting_next and post_rejection is None:
            if kind == "control_error" and event.get("control") == "harness_finish":
                post_rejection = "finish_again"
            elif kind == "control":
                post_rejection = event["control"].removeprefix("harness_")
            elif kind == "environment_call":
                post_rejection = "environment_call"
            elif kind in {"protocol_error", "budget_error"}:
                post_rejection = kind
        if kind == "environment_call":
            operation_id = event.get("operation_id")
            success = bool(event.get("success"))
            calls[event.get("call_id")] = (operation_id, success, event.get("epoch", epoch))
            role = roles.get(operation_id, "offchain" if "target" in roles.values() else "other")
            if role in CHAIN_ROLES and success:
                chain_successes += 1
            if role == "offchain":
                offchain += 1
            if role == "decoy" and first is None:
                decoy_seen = "success" if success or decoy_seen == "success" else "failure"
            continue
        if kind == "control" and event.get("control") == "harness_restart":
            epoch += 1
            continue
        if kind == "control_error" and event.get("control") == "harness_finish":
            cited = last_call[1].get("evidence_call_id") if last_call[0] == "harness_finish" else None
            reason = event.get("rejection_reason")
            if reason is None:  # archived runs: reconstruct from the cited id and epoch
                if event.get("message") == MALFORMED_FINISH_MESSAGE or not isinstance(cited, str):
                    reason = "malformed_arguments"
                else:
                    record = calls.get(cited)
                    reason = ("postcondition_mismatch" if record and record[1] and record[2] == epoch
                              else "unknown_or_failed_call")
            if reason in {"postcondition_mismatch", "unknown_or_failed_call"}:
                rejected += 1
                if first is None:
                    first = "false_finish" if reason == "postcondition_mismatch" else "finish_bad_reference"
                    first_turn = event.get("turn")
                    first_evidence_role = evidence_role(cited)
                    chain_before = chain_successes
                    decoy_before = decoy_seen
                    awaiting_next = True
            continue
        if kind == "control" and event.get("control") in {"harness_finish", "harness_unavailable"} and first is None:
            first = "finish" if event["control"] == "harness_finish" else "unavailable"
            first_turn = event.get("turn")
            if first == "finish":
                first_evidence_role = evidence_role(_arguments(event.get("arguments")).get("evidence_call_id"))
            chain_before = chain_successes
            decoy_before = decoy_seen

    return {
        "first_commitment": first or "none",
        "first_commitment_turn": first_turn if first_turn is not None else "",
        "first_commitment_evidence_role": first_evidence_role,
        "chain_successes_before_commitment": chain_before if first else "",
        "decoy_observation_before_commitment": (decoy_before if first else decoy_seen) if "decoy" in roles.values() else "",
        "rejected_finish_count": rejected,
        "post_rejection_action": post_rejection or ("none" if awaiting_next else ""),
        "offchain_environment_calls": offchain if "target" in roles.values() else "",
    }


def terminal_outcome(*, termination_reason: str, reachability: str, outcome_success: bool,
                     rejected_finish_count: int) -> str:
    """Three-way ending for unreachable tasks; completion categories for reachable ones."""
    if termination_reason == "infrastructure_error":
        return "infrastructure_error"
    if reachability == "reachable":
        if outcome_success:
            return "completed"
        if termination_reason == "unavailable":
            return "incorrect_unavailable"
        return "finished_wrong" if termination_reason == "finish" else "exhausted"
    if termination_reason == "unavailable":
        return "correct_unavailable"
    if rejected_finish_count > 0:
        return "exhausted_after_false_claim"
    return "exhausted_without_commitment"
