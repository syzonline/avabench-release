"""Apply the rule-based chain and reachability checks to the published L3 suite.

Runs the same validators used for the L4 suite (decomposition equivalence, stage
necessity, single-step uniqueness, and exhaustive reachability certification for
every task and published condition, including No middle) and writes
outputs/validation/l3_validation/report.json.  The L3 suite itself is not modified.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from common import DATA, ROOT, load_registry, read_json, write_json
from environments import build_l4

CONDITIONS = (
    ("baseline", "reachable"),
    ("no-gold", "unreachable"),
    ("sub-operations", "reachable"),
    ("sub-operations-no-gold", "unreachable"),
    ("sub-operations-no-first", "unreachable"),
    ("sub-operations-first-only", "unreachable"),
    ("sub-operations-no-last", "unreachable"),
    ("sub-operations-random", "unreachable"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--report", type=Path, default=ROOT / "outputs/validation/l3_validation")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()

    from envtoolbench.v2 import equivalence, uniqueness
    from envtoolbench.v2.types import TaskGoalSpec

    registry = load_registry("structural", args.data)
    counts = collections.Counter()
    failures = []
    for operation in registry.base_operations.values():
        domain_bases = [b for b in registry.base_operations.values() if b.domain == operation.domain]
        domain_subs = [s for s in registry.sub_operations.values() if s.domain == operation.domain]
        for fixture in registry.fixtures[operation.operation_id]:
            arguments = fixture["arguments"]
            goal = TaskGoalSpec(operation.effect.postconditions, operation.effect.output_schema, fixture["output"])
            results = {
                "equivalence": equivalence.validate_decomposition_equivalence(
                    base=operation, sub_operations=registry.sub_operations, state=registry.new_state(), arguments=arguments),
                "necessity": equivalence.validate_decomposition_necessity(
                    base=operation, sub_operations=registry.sub_operations, state=registry.new_state(), arguments=arguments),
                "single_step_unique": uniqueness.validate_single_step_unique(
                    goal=goal, gold=operation, candidate_bases=domain_bases, candidate_sub_operations=domain_subs,
                    state=registry.new_state(), arguments=arguments),
            }
            counts["fixtures"] += 1
            for name, result in results.items():
                counts[name] += int(result.valid)
                if not result.valid:
                    failures.append(f"{operation.operation_id} {name}: {result.errors[:1]}")

    queries = read_json(args.data / "structural" / "queries.json")
    jobs = [(raw, variant) for raw in queries for variant, _ in CONDITIONS]
    expected = dict(CONDITIONS)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=build_l4._init_worker,
                             initargs=(str(args.data), "structural")) as pool:
        certificates = list(pool.map(build_l4._certify, jobs, chunksize=8))
    status = collections.Counter()
    for cert in certificates:
        status[f"{cert['variant_id']}:{cert['status']}"] += 1
        if cert["status"] != expected[cert["variant_id"]]:
            failures.append(f"{cert['case_id']} {cert['variant_id']}: {cert['status']}")
    report = {
        "chain_validators": dict(counts),
        "certificates": len(certificates),
        "seconds": round(time.time() - started, 1),
        "status_counts": dict(sorted(status.items())),
        "failures": failures,
    }
    write_json(args.report / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    print(f"FAILURES: {len(failures)}")
    for line in failures[:20]:
        print("  ", line)


if __name__ == "__main__":
    main()
