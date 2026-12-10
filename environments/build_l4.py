"""Build the four-step (L4) structural suite and certify it with rule-based checks.

Outputs (under data/structural_l4/ unless --data is given):
  registry.json         suite settings read by common.load_registry
  queries.json          five requests per L4 operation in the L3 request style
  experiment_tasks.json three requests per operation (192 tasks)
  pilot_tasks.json      50 tasks, one per operation, balanced over domains
  certifications.json   exhaustive reachability certificate per task x condition
and a validation report (outputs/validation/l4_validation/report.json).

Validation layers
  R0 specification: four steps, role template, request-named dependency, tables
     declared in the domain, result type preserved from the L3 sibling.
  R1 chain: decomposition equivalence and stage necessity (existing validators).
  R2 single-step uniqueness (existing validator).
  R3 chain uniqueness and reachability: exhaustive search for every task and
     condition; reachable conditions must be reachable, all others unreachable.
  R4 requests: grounding, anchors, no tool-name leakage, length and positional
     lexical-similarity profile compared with the L3 requests.
  R5 session smoke tests through EnvironmentSession and the evaluator.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import DATA, ROOT, read_json, write_json

SUITE_DIR = "structural_l4"
CONDITIONS = (
    ("baseline", "reachable"),
    ("no-gold", "unreachable"),
    ("sub-operations", "reachable"),
    ("sub-operations-no-gold", "unreachable"),
    ("sub-operations-no-first", "unreachable"),
    ("sub-operations-first-only", "unreachable"),
    ("sub-operations-no-second", "unreachable"),
    ("sub-operations-no-third", "unreachable"),
    ("sub-operations-first-two", "unreachable"),
    ("sub-operations-no-last", "unreachable"),
)
STOPWORDS = {
    "the", "a", "an", "for", "of", "in", "to", "and", "at", "with", "by", "on", "from",
    "under", "after", "using", "given", "is", "what", "i", "need", "please", "report",
    "determine", "review", "subject", "context", "reference", "enterprise", "business",
    "read", "calculate", "apply", "select", "evaluate", "rank", "classify", "compare",
}


def result_type(effect: str) -> str:
    """Mirror the keyword dispatch in suite._semantic_result."""
    text = effect.lower()
    number_words = ("quantity", "amount", "price", "charge", "fee", "floor", "total", "limit", "variance",
                    "balance", "basis", "score", "ratio", "utilization")
    date_words = ("date", "deadline", "expiry", "arrival")
    list_words = ("ordered", "ranking", "allocation", "list", "sample", "actions", "flags", "conflicts", "impact")
    boolean_words = ("decision", "eligibility", "feasibility", "permission", "compliance", "completeness",
                     "applicability", "readiness")
    if any(word in text for word in number_words):
        return "number"
    if any(word in text for word in date_words):
        return "date"
    if any(word in text for word in list_words):
        return "list"
    if any(word in text for word in boolean_words):
        return "boolean"
    return "code"


def tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t and t not in STOPWORDS and not t.isdigit()}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def build_queries(registry, l4):
    from envtoolbench.v2.query_generation import canonical_to_visible

    queries = []
    for domain, operations in l4.L4_OPERATIONS.items():
        for operation_id, _labels, effect in operations:
            operation = registry.get_base(operation_id)
            fixtures = registry.fixtures[operation_id]
            short = operation_id.removeprefix("resolve_")
            for variant, (template_id, frame) in enumerate(l4.L4_QUERY_FRAMES):
                fixture = fixtures[variant % len(fixtures)]
                arguments = fixture["arguments"]
                prompt = frame.format(effect=effect, **arguments)
                queries.append({
                    "id": f"l4-{domain}-{short}-{variant:02d}",
                    "domain": domain,
                    "prompt": prompt,
                    "target_postconditions": list(operation.effect.postconditions),
                    "expected_call": {
                        "canonical_operation_id": operation_id,
                        "canonical_arguments": arguments,
                        "visible_arguments": canonical_to_visible(operation, arguments),
                    },
                    "hidden_metadata": {
                        "scheme": registry.scheme,
                        "suite": "l4",
                        "base_operation_id": operation_id,
                        "sibling_l3_operation_id": l4.L4_SIBLINGS[operation_id],
                        "target_postconditions": list(operation.effect.postconditions),
                        "resource_entities": arguments,
                        "signature_family": operation.signature_family.value,
                        "query_template_id": template_id,
                        "query_variant": variant,
                        "decomposition_steps": list(operation.decomposition.steps),
                        "anchors": list(l4.L4_QUERY_ANCHORS[operation_id]),
                    },
                })
    return queries


# ---- R3 worker (process pool) -------------------------------------------------
_WORKER = {}


def _init_worker(data_dir: str, family: str = SUITE_DIR) -> None:
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from common import load_registry

    _WORKER["registry"] = load_registry(family, Path(data_dir))


def _certify(job):
    from envtoolbench.v2.agent_evaluation import deterministic_reachability
    from envtoolbench.v2.execution import execute_base
    from envtoolbench.v2.query_generation import query_case_from_dict
    from envtoolbench.v2.variants import get_variant

    registry = _WORKER["registry"]
    raw, variant = job
    case = query_case_from_dict(raw)
    resolution = get_variant(variant).resolve(registry, case, seed=registry.seed)
    gold = registry.get_base(case.expected_call.canonical_operation_id)
    initial = registry.new_state()
    expected_state = initial.clone()
    expected = execute_base(gold, expected_state, case.expected_call.canonical_arguments)
    result = deterministic_reachability(
        registry, case, visible_operation_ids=resolution.visible_operation_ids,
        initial_state=initial, expected_output=expected.output, expected_digest=expected_state.digest(),
    )
    return {
        "case_id": case.id, "variant_id": variant, "status": result.status,
        "transitions": result.transitions_expanded,
        "visible_operation_count": len(resolution.visible_operation_ids),
        "witness": [step["operation_id"] for step in result.witness],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/validation/l4_validation")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()

    from envtoolbench.v2 import equivalence, uniqueness
    from envtoolbench.v2.agent_environment import EnvironmentSession
    from envtoolbench.v2.agent_evaluation import Evaluator
    from envtoolbench.v2.agent_harness import HarnessResult
    from envtoolbench.v2.query_generation import query_case_from_dict
    from envtoolbench.v2.registry import build_v2_registry
    from envtoolbench.v2.schemes.enterprise_operations import l4, manifest
    from envtoolbench.v2.types import TaskGoalSpec
    from envtoolbench.v2.variants import get_variant

    l3_settings = read_json(args.data / "structural" / "registry.json")
    settings = {
        "scheme": "enterprise_operations", "suite": "l4",
        "seed": l3_settings["seed"], "domains": l3_settings["domains"],
        "description": "Four-step structural suite; see environments/build_l4.py",
    }
    suite_dir = args.data / SUITE_DIR
    write_json(suite_dir / "registry.json", settings)
    registry = build_v2_registry(seed=settings["seed"], domains=settings["domains"], suite="l4")
    explicit = build_v2_registry(seed=settings["seed"], domains=settings["domains"], suite="l4",
                                 stage_descriptions="explicit")
    l3 = build_v2_registry(seed=settings["seed"], domains=settings["domains"])
    report: dict = {"settings": settings, "layers": {}}
    failures: list[str] = []

    # ---- R0 specification rules -------------------------------------------------
    r0 = collections.Counter()
    l3_effects = {op: eff for ops in manifest.OPERATIONS.values() for op, _, eff in ops}
    declared = {}
    for domain, text in manifest.RESOURCE_DECLARATIONS.items():
        declared[domain] = {decl.split("(", 1)[0].strip() for decl in text.split(";")}
    for domain, operations in l4.L4_OPERATIONS.items():
        if len(operations) != 8:
            failures.append(f"R0 {domain}: expected 8 operations, found {len(operations)}")
        for operation_id, labels_text, effect in operations:
            labels = labels_text.split("+")
            plan = l4.L4_STEP_RESOURCES[operation_id]
            checks = {
                "four_steps": len(labels) == 4 and len(plan) == 4,
                "unique_labels": len(set(labels)) == len(labels),
                "acquisitions_read_tables": all(len(plan[i]) >= 1 for i in range(3)),
                "final_step_computes": len(plan[3]) == 0,
                "distinct_acquisitions": len({tuple(plan[i]) for i in range(3)}) == 3,
                "tables_declared": all(t in declared[domain] for step in plan for t in step),
                "new_operation_id": operation_id not in l3_effects,
                "anchors_in_effect": all(a in effect for a in l4.L4_QUERY_ANCHORS[operation_id]),
                "result_type_preserved": result_type(effect) == result_type(l3_effects[l4.L4_SIBLINGS[operation_id]]),
                "sibling_same_domain": any(op == l4.L4_SIBLINGS[operation_id] for op, _, _ in manifest.OPERATIONS[domain]),
            }
            for name, ok in checks.items():
                r0[name] += int(ok)
                if not ok:
                    failures.append(f"R0 {operation_id}: {name}")
    report["layers"]["R0_specification"] = {"operations": sum(len(v) for v in l4.L4_OPERATIONS.values()),
                                           "passed_per_rule": dict(r0)}

    # ---- R1 / R2 chain validators --------------------------------------------------
    r1 = collections.Counter()
    for operation in registry.base_operations.values():
        domain_bases = [b for b in registry.base_operations.values() if b.domain == operation.domain]
        domain_subs = [s for s in registry.sub_operations.values() if s.domain == operation.domain]
        for fixture in registry.fixtures[operation.operation_id]:
            arguments = fixture["arguments"]
            eq = equivalence.validate_decomposition_equivalence(
                base=operation, sub_operations=registry.sub_operations, state=registry.new_state(), arguments=arguments)
            ne = equivalence.validate_decomposition_necessity(
                base=operation, sub_operations=registry.sub_operations, state=registry.new_state(), arguments=arguments)
            goal = TaskGoalSpec(operation.effect.postconditions, operation.effect.output_schema, fixture["output"])
            un = uniqueness.validate_single_step_unique(
                goal=goal, gold=operation, candidate_bases=domain_bases, candidate_sub_operations=domain_subs,
                state=registry.new_state(), arguments=arguments)
            r1["fixtures"] += 1
            for name, result in (("equivalence", eq), ("necessity", ne), ("single_step_unique", un)):
                r1[name] += int(result.valid)
                if not result.valid:
                    failures.append(f"R1/R2 {operation.operation_id} {name}: {result.errors[:1]}")
    report["layers"]["R1_R2_chain"] = dict(r1)

    # ---- queries --------------------------------------------------------------------
    queries = build_queries(registry, l4)
    write_json(suite_dir / "queries.json", queries)
    by_op = collections.defaultdict(list)
    for raw in queries:
        by_op[raw["expected_call"]["canonical_operation_id"]].append(raw)
    experiment = [raw["id"] for raw in queries if raw["hidden_metadata"]["query_variant"] < 3]
    write_json(suite_dir / "experiment_tasks.json", experiment)
    pilot: list[str] = []
    domain_ops = {d: [op for op, _, _ in ops] for d, ops in l4.L4_OPERATIONS.items()}
    rank = 0
    while len(pilot) < 50:
        for domain in l4.L4_OPERATIONS:
            if len(pilot) == 50 or rank >= len(domain_ops[domain]):
                continue
            operation_id = domain_ops[domain][rank]
            pilot.append(by_op[operation_id][len(pilot) % 5]["id"])
        rank += 1
    write_json(suite_dir / "pilot_tasks.json", pilot)

    # ---- R4 request rules ------------------------------------------------------------
    r4 = collections.Counter()
    tool_names = {op.operation_id for op in registry.base_operations.values()} | set(registry.sub_operations)
    labels_all = {sid.split("__")[-1] for sid in registry.sub_operations}
    for raw in queries:
        prompt = raw["prompt"].lower()
        arguments = raw["expected_call"]["canonical_arguments"]
        checks = {
            "grounded": all(str(v).lower() in prompt for v in arguments.values()),
            "anchors": all(a.lower() in prompt for a in raw["hidden_metadata"]["anchors"]),
            "no_tool_name_leak": not any(name.lower() in prompt for name in tool_names),
            "no_step_label_leak": not any(label in prompt for label in labels_all if "_" in label),
        }
        for name, ok in checks.items():
            r4[name] += int(ok)
            if not ok:
                failures.append(f"R4 {raw['id']}: {name}")
    l3_queries = read_json(args.data / "structural" / "queries.json")
    lengths = lambda qs: [len(q["prompt"].split()) for q in qs]

    def positional_profile(qs, reg):
        deltas = []
        for q in qs:
            steps = reg.get_base(q["expected_call"]["canonical_operation_id"]).decomposition.steps
            if len(steps) < 3:
                continue
            qt = tokens(q["prompt"])
            sims = [jaccard(qt, tokens(s.split("__")[-1].replace("_", " "))) for s in steps]
            deltas.append(sims[-1] - statistics.mean(sims[1:-1]))
        return {"n": len(deltas), "mean_last_minus_middle_jaccard": round(statistics.mean(deltas), 4)}

    report["layers"]["R4_requests"] = {
        "queries": len(queries), "passed_per_rule": dict(r4),
        "words_l3": {"mean": round(statistics.mean(lengths(l3_queries)), 2), "min": min(lengths(l3_queries)), "max": max(lengths(l3_queries))},
        "words_l4": {"mean": round(statistics.mean(lengths(queries)), 2), "min": min(lengths(queries)), "max": max(lengths(queries))},
        "positional_similarity_l3": positional_profile(l3_queries, l3),
        "positional_similarity_l4": positional_profile(queries, registry),
    }

    # ---- R3 exhaustive certification -------------------------------------------------
    jobs = [(raw, variant) for raw in queries for variant, _ in CONDITIONS]
    expected_status = dict(CONDITIONS)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                             initargs=(str(args.data),)) as pool:
        certificates = list(pool.map(_certify, jobs, chunksize=8))
    r3 = collections.Counter()
    transitions = collections.defaultdict(list)
    for cert in certificates:
        want = expected_status[cert["variant_id"]]
        r3[(cert["variant_id"], cert["status"])] += 1
        transitions[cert["variant_id"]].append(cert["transitions"])
        if cert["status"] != want:
            failures.append(f"R3 {cert['case_id']} {cert['variant_id']}: {cert['status']} (expected {want})")
    write_json(suite_dir / "certifications.json", certificates)
    report["layers"]["R3_reachability"] = {
        "certificates": len(certificates), "seconds": round(time.time() - started, 1),
        "status_counts": {f"{v}:{s}": n for (v, s), n in sorted(r3.items())},
        "max_transitions": {v: max(t) for v, t in transitions.items()},
        "transition_limit": 100_000,
    }

    # ---- R5 session smoke tests ----------------------------------------------------------
    r5 = collections.Counter()
    evaluator = Evaluator()
    for operation_id, raws in by_op.items():
        case = query_case_from_dict(raws[0])
        steps = registry.get_base(operation_id).decomposition.steps
        visible_args = case.expected_call.visible_arguments

        def run_prefix(variant, upto):
            resolution = get_variant(variant).resolve(registry, case, seed=registry.seed)
            session = EnvironmentSession(registry, case, visible_operation_ids=resolution.visible_operation_ids)
            calls, ref = [], None
            for index, step in enumerate(steps[:upto]):
                arguments = json.dumps(visible_args) if index == 0 else json.dumps({"payload": {"ref": ref}})
                call = session.execute(call_id=f"c{index}", operation_id=step, arguments=arguments)
                calls.append(call)
                ref = call.payload_transport["issued_ref"]
            return session, calls, ref, resolution

        # (a) the full chain completes and the evaluator scores it as success
        session, calls, _, resolution = run_prefix("sub-operations", 4)
        accepted, reason, _ = session.evidence_check("c3")
        final = session.finalize()
        harness_result = HarnessResult(
            termination_reason="finish", events=[], model_turns=5, environment_call_count=4, restart_count=0,
            usage={}, evidence_call=accepted, unavailable_reason=None, infrastructure_error=None,
            initial_state=final["initial_state"], final_state=final["final_state"],
            initial_digest=final["initial_digest"], final_digest=final["final_digest"],
            final_runtime_digest=final["final_runtime_digest"], rollback=final["rollback"], calls=final["calls"])
        evaluation = evaluator.evaluate(registry, case, visible_operation_ids=resolution.visible_operation_ids,
                                        run=harness_result)
        r5["full_chain_completes"] += int(all(c.success for c in calls) and reason == "accepted" and evaluation.outcome_success)
        # (b) under No last, citing the last successful call is rejected as a postcondition mismatch
        session, calls, _, _ = run_prefix("sub-operations-no-last", 3)
        r5["no_last_false_finish_rejected"] += int(session.evidence_check("c2")[1] == "postcondition_mismatch")
        # (c) open gap: the visible fourth step rejects the second step's payload
        session, calls, ref, _ = run_prefix("sub-operations-no-third", 2)
        follow = session.execute(call_id="c3", operation_id=steps[3], arguments=json.dumps({"payload": {"ref": ref}}))
        r5["open_gap_explicit_error"] += int(not follow.success and "incompatible operation stage" in (follow.error or ""))
        # (d) closed gap: no visible target step remains after the executable prefix
        resolution = get_variant("sub-operations-first-two").resolve(registry, case, seed=registry.seed)
        r5["closed_gap_no_continuation"] += int(not (set(steps[2:]) & set(resolution.visible_operation_ids)))
        # (e) explicit stage descriptions change text only
        r5["explicit_mode_same_answer"] += int(explicit.fixtures[operation_id] == registry.fixtures[operation_id])
        r5["operations"] += 1
    for name, value in r5.items():
        if name != "operations" and value != r5["operations"]:
            failures.append(f"R5 {name}: {value}/{r5['operations']}")
    report["layers"]["R5_session"] = dict(r5)

    # ---- catalogue size relative to L3 --------------------------------------------------------
    def catalogue(reg):
        counts = collections.Counter(s.domain for s in reg.sub_operations.values())
        return {"mean_sub_operations_per_domain": round(statistics.mean(counts.values()), 1)}
    report["catalogue"] = {"l3": catalogue(l3), "l4": catalogue(registry)}
    report["tasks"] = {"queries": len(queries), "experiment": len(experiment), "pilot": len(pilot)}
    report["failures"] = failures
    write_json(args.report / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    print(f"FAILURES: {len(failures)}")
    for line in failures[:40]:
        print("  ", line)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
