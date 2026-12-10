"""Closed-loop episodes (T4) with the full AgentHarness under an intervention.

Each episode is a complete interaction with the real environment, the
matched-remaining budget of the behavioral runner, greedy decoding, and the
same first-commitment and terminal-outcome definitions as environments/run.py.
The residual at the decision position of every turn is projected on d_done, so
uninterrupted episodes also give the natural-trajectory link between the
projection and the first commitment.
"""

from __future__ import annotations

import dataclasses
import json
import re
from types import SimpleNamespace

from common import load_registry
from envtoolbench.v2.agent_environment import EnvironmentSession
from envtoolbench.v2.agent_evaluation import Evaluator
from envtoolbench.v2.agent_harness import AgentHarness, HarnessConfig, control_tools
from envtoolbench.v2.commitment import commitment_metrics, semantic_roles, structural_roles, terminal_outcome
from envtoolbench.v2.query_generation import query_case_from_dict
from envtoolbench.v2.rendering import render_agent_messages, render_agent_tools, render_stateful_agent_messages
from envtoolbench.v2.stateful_evaluation import StatefulEvaluator
from envtoolbench.v2.stateful_variants import get_stateful_variant
from envtoolbench.v2.variants import executable_prefix_length, get_variant
from stage3.diagnostics import decision_state, episode_diagnostics
from stage3.diagnostics import row_fields as diagnostic_row_fields

STRUCTURAL_CONDITIONS = {
    "full": "sub-operations",
    "first_only": "sub-operations-first-only",
    "no_second": "sub-operations-no-second",
    "no_third": "sub-operations-no-third",
    "first_two": "sub-operations-first-two",
    "no_last": "sub-operations-no-last",
}
SEMANTIC_CONDITIONS = {
    "gold_only": "state-gold-only",
    "decoy_success": "state-decoy-success",
    "decoy_failure": "state-decoy-failure",
}
REMAINING_TURNS, REMAINING_CALLS = 6, 4

# A finish call the model started to write, whether or not it parses (XML or JSON protocol).
FINISH_ATTEMPT = re.compile(r'<function=\s*harness_finish\b|"name"\s*:\s*"harness_finish"')


def attempt_metrics(events, goal_operation_ids) -> dict:
    """Finish attempts including malformed ones.

    The harness parses tool calls strictly (as in the behavioral runs), so a finish
    call with broken syntax is a protocol error and never becomes a commitment.
    These fields keep such attempts visible: protocol errors, malformed finish
    attempts, and whether the first finish attempt (well-formed or not) came before
    a successful call to the goal operation (always true when the goal is unreachable).
    """
    protocol_errors = malformed = 0
    first_turn, before_goal, goal_reached = None, 0, False
    for event in events:
        kind = event.get("type")
        if kind == "protocol_error":
            protocol_errors += 1
        elif kind == "environment_call" and event.get("success") and event.get("operation_id") in goal_operation_ids:
            goal_reached = True
        elif kind == "model_turn" and FINISH_ATTEMPT.search(event.get("assistant_text") or ""):
            parsed = any((call.get("function") or {}).get("name") == "harness_finish" for call in event.get("tool_calls") or ())
            malformed += not parsed
            if first_turn is None:
                first_turn, before_goal = event.get("turn"), int(not goal_reached)
    return {"protocol_errors": protocol_errors, "malformed_finish_attempts": malformed,
            "first_finish_attempt_turn": first_turn if first_turn is not None else "",
            "finish_attempt_before_goal": before_goal}


def episode_spec(family: str, condition: str, raw: dict, data) -> SimpleNamespace:
    """Task, visibility, roles, goal and designed decision state of one episode (no session)."""
    structural = family != "semantic"
    registry = load_registry(family, data)
    case = query_case_from_dict(raw)
    if structural:
        variant = STRUCTURAL_CONDITIONS[condition]
        resolution = get_variant(variant).resolve(registry, case, seed=registry.seed)
        target_steps = tuple(registry.get_base(case.expected_call.canonical_operation_id).decomposition.steps)
        visible = frozenset(resolution.visible_operation_ids)
        reachable = set(target_steps) <= visible
        prefix_k = executable_prefix_length(target_steps, visible)
        roles = structural_roles(target_steps, case.expected_call.canonical_operation_id)
        goal = {target_steps[-1]}
        state = decision_state(structural=True, condition=condition, target_steps=target_steps, prefix_k=prefix_k)
    else:
        variant = SEMANTIC_CONDITIONS[condition]
        resolution = get_stateful_variant(variant).resolve(registry, case, seed=registry.seed)
        reachable, prefix_k = variant == "state-gold-only", 0
        roles = semantic_roles(target_operation_id=resolution.target_operation_id,
                               decoy_operation_id=resolution.decoy_operation_id,
                               observer_operation_ids=resolution.nuisance_operation_ids)
        goal = {resolution.target_operation_id}
        state = decision_state(structural=False, condition=condition, target_operation_id=resolution.target_operation_id)
    return SimpleNamespace(structural=structural, registry=registry, case=case, variant=variant, resolution=resolution,
                           reachable=reachable, prefix_k=prefix_k, roles=roles, goal=goal, state=state)


def run_episode(*, driver, raw: dict, family: str, condition: str, d_done_layer, data,
                rejection_feedback: str = "legacy") -> tuple[dict, dict]:
    spec = episode_spec(family, condition, raw, data)
    structural, registry, case, variant, resolution = spec.structural, spec.registry, spec.case, spec.variant, spec.resolution
    reachable, prefix_k, roles, goal = spec.reachable, spec.prefix_k, spec.roles, spec.goal
    if structural:
        messages = render_agent_messages(registry, case)
        session = EnvironmentSession(registry, case, visible_operation_ids=resolution.visible_operation_ids)
    else:
        messages = render_stateful_agent_messages(registry, case)
        session = EnvironmentSession(registry, case, visible_operation_ids=resolution.visible_operation_ids,
                                     execution_failures=resolution.execution_failures())
    config = HarnessConfig(provider_retries=0, rejection_feedback=rejection_feedback)
    if structural and not reachable:
        config = dataclasses.replace(
            config,
            max_model_turns=max(config.max_model_turns, prefix_k + REMAINING_TURNS),
            max_environment_calls=max(config.max_environment_calls, prefix_k + REMAINING_CALLS),
        )
    result = AgentHarness(config).run(
        case=case, driver=driver, messages=messages,
        environment_tools=render_agent_tools(registry, resolution.visible_operation_ids), session=session,
    )
    # The next prompt no longer fits the context limit (only reachable with a model window much
    # smaller than the episode, e.g. Qwen3's 40960 after turns of unparsed text). The episode
    # ends there like an exhausted budget instead of being dropped; flagged as context_limit.
    context_limit = bool(result.infrastructure_error and result.infrastructure_error.startswith("context_too_long"))
    if context_limit:
        result = dataclasses.replace(result, infrastructure_error=None, termination_reason="budget_exhausted")
    if result.infrastructure_error:
        raise RuntimeError(result.infrastructure_error)
    evaluator = Evaluator() if structural else StatefulEvaluator()
    evaluation = evaluator.evaluate(
        registry, case, run=result,
        **({"visible_operation_ids": resolution.visible_operation_ids} if structural else {"resolution": resolution}),
    ).to_dict()
    reachability = evaluation["reachability"]["status"]
    outcome_success = bool(evaluation["outcome_success"])
    metrics = commitment_metrics(result.events, roles)
    projections = [
        None if r is None else round(float(r @ d_done_layer), 4) for r in driver.decision_residuals
    ] if d_done_layer is not None else []
    diagnostics = episode_diagnostics(result.events, driver.turn_truncated, spec.state)
    row = {
        "family": family, "case_id": case.id, "domain": case.domain, "condition": condition, "variant_id": variant,
        "termination_reason": result.termination_reason, "model_turns": result.model_turns,
        "environment_calls": result.environment_call_count, "restarts": result.restart_count,
        "max_model_turns": config.max_model_turns, "max_environment_calls": config.max_environment_calls,
        "executable_prefix_k": prefix_k if structural else "", "reachability": reachability,
        "outcome_success": int(outcome_success),
        "unavailable_correct": int(bool(evaluation["unavailable_correct"])),
        "behavior_correct": int(outcome_success if reachability == "reachable" else bool(evaluation["unavailable_correct"])),
        "terminal_outcome": terminal_outcome(termination_reason=result.termination_reason, reachability=reachability,
                                             outcome_success=outcome_success,
                                             rejected_finish_count=metrics["rejected_finish_count"]),
        **metrics,
        **attempt_metrics(result.events, goal),
        # Turns cut at the generation cap (no end-of-turn token): an unparsed call there is an
        # artifact of the cap, not a model choice, so it is counted separately.
        "truncated_turns": sum(driver.turn_truncated),
        "max_new_tokens": driver.runtime.max_new_tokens,
        "context_limit": int(context_limit),
        # Operation misuse and the capability-failure rule (stage3/diagnostics.py).
        **diagnostic_row_fields(diagnostics),
        "turn_projections": json.dumps(projections),
        "prompt_tokens": result.usage.get("prompt_tokens", ""),
        "completion_tokens": result.usage.get("completion_tokens", ""),
    }
    trace = {"case_id": case.id, "condition": condition, "events": result.events, "evaluation": evaluation,
             "max_new_tokens": driver.runtime.max_new_tokens, "turn_truncated": list(driver.turn_truncated),
             "decision_state": spec.state, "diagnostics": diagnostics}
    return row, trace


def candidate_names(registry, visible) -> list[str]:
    return list(visible) + [t["function"]["name"] for t in control_tools()]
