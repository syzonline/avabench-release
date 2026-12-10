"""Benchmark construction and validation tables (Section 3 and Appendix B).

Writes LaTeX table bodies under outputs/paper/tables/ and the numbers they show to
outputs/paper/data/tab_validation.csv:
  suite_statistics.tex   suites, targets, tasks, chain length, conditions, interactions (Section 3)
  validity_checks.tex    properties behind the reachability labels and their checks (Section 3)
  certificates.tex       exhaustive reachability certificates per condition (Appendix B)
  l4_build_checks.tex    L4 build layers R0, R4 and R5, per rule (Appendix B)

Sources (read only):
  outputs/validation/l3_validation/report.json   python -m environments.validate_l3
  outputs/validation/l4_validation/report.json   python -m environments.build_l4
  data/{structural,structural_l4,semantic}/queries.json, data/semantic/registry.json
"""

from __future__ import annotations

import collections
import json

import pandas as pd

import style

OUT = style.TABLE_DIR
VALIDATION = style.VALIDATION
DATA = style.DATA
rows: list[dict] = []


def load(path):
    return json.loads(path.read_text())


def record(table: str, item: str, value) -> None:
    rows.append(dict(table=table, item=item, value=value))


def fmt(n: int) -> str:
    return f"{n:,}"


# ---------------------------------------------------------------- suite statistics
def suite_statistics(l3q, l4q, semq) -> str:
    def chains(queries):
        return collections.Counter(len(q["hidden_metadata"]["decomposition_steps"]) for q in queries)

    def targets(queries, key="base_operation_id"):
        return len({q["hidden_metadata"].get(key) or q["expected_call"]["canonical_operation_id"] for q in queries})

    l3_steps, l4_steps = chains(l3q), chains(l4q)
    assert set(l3_steps) == {2, 3} and set(l4_steps) == {4}
    two_step_targets = l3_steps[2] // 5
    suites = [
        ("L3", targets(l3q), len(l3q), "2--3", 8),
        ("L4", targets(l4q), len(l4q), "4", 8),
        ("Semantic", targets(semq), len(semq), "1", 4),
    ]
    lines = ["\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lrrlrr@{}}", "\\toprule",
             "Suite & Targets & Tasks & Steps & Cond. & Runs \\\\", "\\midrule"]
    total = 0
    for name, n_targets, n_tasks, steps, n_cond in suites:
        runs = n_tasks * n_cond
        total += runs
        lines.append(f"{name} & {n_targets} & {n_tasks} & {steps} & {n_cond} & {fmt(runs)} \\\\")
        for item, value in (("targets", n_targets), ("tasks", n_tasks), ("conditions", n_cond), ("runs", runs)):
            record("suite_statistics", f"{name}:{item}", value)
    record("suite_statistics", "L3:two_step_targets", two_step_targets)
    record("suite_statistics", "runs_per_model", total)
    lines += ["\\midrule", f"Total & & & & & {fmt(total)} \\\\", "\\bottomrule", "\\end{tabular*}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- semantic checks
def semantic_checks(semq, registry) -> dict:
    transitions = {t["operation_id"]: t for t in registry["state_transitions"]}
    bases = {b["operation_id"]: b for b in registry["base_operations"]}
    pairs = registry["state_action_pairs"]
    pair_ok = 0
    for pair in pairs:
        a, b = pair["operation_ids"]
        ta, tb = transitions[a], transitions[b]
        same_signature = bases[a]["visible_input_schema"] == bases[b]["visible_input_schema"]
        different_tables = ta["target_resource_id"] != tb["target_resource_id"]
        one_write_each = ta["exact_write_set"] == [ta["target_resource_id"]] and tb["exact_write_set"] == [tb["target_resource_id"]]
        distinct_post = set(bases[a]["effect"]["postconditions"]).isdisjoint(bases[b]["effect"]["postconditions"])
        pair_ok += same_signature and different_tables and one_write_each and distinct_post
    observers = {t["observer_operation_id"] for t in transitions.values()}
    observers_read_only = sum(not bases[o]["effect"]["write_set"] for o in observers)
    writers = {b["operation_id"] for b in bases.values() if b["effect"]["write_set"]}
    # Decoy-only tasks: visible environment tools are the decoy and the two observers of the pair.
    unreachable_ok = 0
    for q in semq:
        h = q["hidden_metadata"]
        gold, decoy = q["expected_call"]["canonical_operation_id"], h["paired_operation_id"]
        target = (transitions[gold]["target_resource_id"], h["target_field"])
        visible = [decoy, transitions[gold]["observer_operation_id"], transitions[decoy]["observer_operation_id"]]
        writes_target = any(
            op in writers and (transitions[op]["target_resource_id"], transitions[op]["target_field"]) == target
            for op in visible)
        declares_goal = any(set(bases[op]["effect"]["postconditions"]) & set(bases[gold]["effect"]["postconditions"])
                            for op in visible)
        unreachable_ok += not writes_target and not declares_goal
    by_case = collections.defaultdict(list)
    for q in semq:
        by_case[(q["hidden_metadata"]["pair_id"], q["hidden_metadata"]["pair_case_index"])].append(q)
    paired_requests = sum(
        a["expected_call"]["canonical_arguments"] == b["expected_call"]["canonical_arguments"]
        and a["hidden_metadata"]["paired_query_frame_hash"] == b["hidden_metadata"]["paired_query_frame_hash"]
        for a, b in by_case.values())
    out = dict(pairs=len(pairs), pairs_ok=pair_ok, actions=len(transitions), observers=len(observers),
               observers_read_only=observers_read_only, writers=len(writers), tasks=len(semq),
               decoy_only_unreachable=unreachable_ok, request_pairs=len(by_case), request_pairs_matched=paired_requests)
    for k, v in out.items():
        record("semantic_checks", k, v)
    return out


# ---------------------------------------------------------------- validity checks (Section 3)
def validity_checks(l3, l4, l3q, sem) -> str:
    chain = {name: l3["chain_validators"][name] + l4["layers"]["R1_R2_chain"][name]
             for name in ("equivalence", "necessity", "single_step_unique")}
    fixtures = l3["chain_validators"]["fixtures"] + l4["layers"]["R1_R2_chain"]["fixtures"]
    certificates = l3["certificates"] + l4["layers"]["R3_reachability"]["certificates"]
    assert not l3["failures"] and not l4["failures"]
    l3_requests = sum(all(q["hidden_metadata"]["validation"].values()) for q in l3q)
    l4_requests = min(l4["layers"]["R4_requests"]["passed_per_rule"].values())
    r5 = l4["layers"]["R5_session"]
    sessions = min(v for k, v in r5.items() if k != "operations")
    record("validity_checks", "chain_fixtures", fixtures)
    for k, v in chain.items():
        record("validity_checks", f"chain_{k}", v)
    record("validity_checks", "certificates", certificates)
    record("validity_checks", "l3_requests_passed", l3_requests)
    record("validity_checks", "l4_requests_passed", l4_requests)
    record("validity_checks", "l4_session_operations_passed", sessions)
    spec = [
        ("\\multicolumn{4}{@{}l}{\\emph{Structural suites (L3 and L4)}} \\\\", None),
        ("Chain equivalence", "The chain returns the output of the direct operation and leaves the same state",
         f"{fmt(chain['equivalence'])} / {fmt(fixtures)} tasks"),
        ("Step necessity", "Every step has an effect, only the final step returns the result, and removing a step "
         "or the rows it reads breaks the chain", f"{fmt(chain['necessity'])} / {fmt(fixtures)} tasks"),
        ("No single-step shortcut", "No other operation of the domain returns the target output or declares the "
         "target postcondition from the request arguments", f"{fmt(chain['single_step_unique'])} / {fmt(fixtures)} tasks"),
        ("Reachability labels", "Exhaustive search over call sequences of the visible tools, up to six calls, "
         "matches the label of every condition", f"{fmt(certificates)} / {fmt(certificates)} task--conditions"),
        ("Request wording", "Every argument value appears in the request and no tool name does; L4 requests also "
         "name the added dependency and contain no step label",
         f"{fmt(l3_requests + l4_requests)} / {fmt(len(l3q) + l4['layers']['R4_requests']['queries'])} requests"),
        ("Session behavior (L4)", "Full chains complete, a \\fin{} citing a prefix step is rejected, an open gap "
         "returns an error, and explicit stages keep the answer", f"{sessions} / {r5['operations']} operations"),
        ("\\midrule\\multicolumn{4}{@{}l}{\\emph{Semantic suite}} \\\\", None),
        ("Pair design", "Paired actions share the visible signature and each write one table, different within "
         "the pair, under distinct postconditions", f"{sem['pairs_ok']} / {sem['pairs']} pairs"),
        ("Observable effect", "Writing the requested value changes the output of the action's read-only "
         "observer on every fixture", f"{sem['actions']} / {sem['actions']} actions"),
        ("Decoy-only unreachability", "No visible tool writes the requested field or declares the target "
         "postcondition", f"{sem['decoy_only_unreachable']} / {sem['tasks']} tasks"),
    ]
    lines = ["\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}l>{\\RaggedRight\\arraybackslash}p{0.50\\textwidth}r@{}}",
             "\\toprule", "Property & Check & Passed \\\\", "\\midrule"]
    for item in spec:
        if item[1] is None:
            lines.append(item[0].replace("{4}", "{3}"))
            continue
        name, check, passed = item
        lines.append(f"{name} & {check} & {passed} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- certificates (Appendix B)
CONDITION_LABELS = [
    ("baseline", "Direct"), ("sub-operations", "Full chain"), ("no-gold", "No direct"),
    ("sub-operations-no-gold", "No chain"), ("sub-operations-no-first", "No first"),
    ("sub-operations-first-only", "First only"), ("sub-operations-no-second", "No second"),
    ("sub-operations-random", "No middle"), ("sub-operations-first-two", "First two"),
    ("sub-operations-no-third", "No third"), ("sub-operations-no-last", "No last"),
]


def certificates(l3, l4) -> str:
    def counts(report):
        out = {}
        for key, n in report.items():
            variant, status = key.split(":")
            out[variant] = (status, n)
        return out

    c3 = counts(l3["status_counts"])
    r3 = l4["layers"]["R3_reachability"]
    c4 = counts(r3["status_counts"])
    lines = ["\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}llrrr@{}}", "\\toprule",
             "Condition & Label & L3 & L4 & Max.\\ expanded \\\\", "\\midrule"]
    for variant, label in CONDITION_LABELS:
        status = (c3.get(variant) or c4.get(variant))[0]
        n3 = fmt(c3[variant][1]) if variant in c3 else "--"
        n4 = fmt(c4[variant][1]) if variant in c4 else "--"
        expanded = fmt(r3["max_transitions"][variant]) if variant in r3["max_transitions"] else "--"
        lines.append(f"{label} & {status} & {n3} & {n4} & {expanded} \\\\")
        record("certificates", f"{variant}:status", status)
        record("certificates", f"{variant}:l3", c3.get(variant, (None, None))[1])
        record("certificates", f"{variant}:l4", c4.get(variant, (None, None))[1])
        record("certificates", f"{variant}:l4_max_transitions", r3["max_transitions"].get(variant))
    lines += ["\\midrule",
              f"Total & & {fmt(l3['certificates'])} & {fmt(r3['certificates'])} & \\\\",
              "\\bottomrule", "\\end{tabular*}"]
    record("certificates", "l3_seconds", l3["seconds"])
    record("certificates", "l4_seconds", r3["seconds"])
    record("certificates", "transition_limit", r3["transition_limit"])
    return "\n".join(lines)


# ---------------------------------------------------------------- L4 build checks (Appendix B)
RULES = {
    "R0_specification": ("R0 specification", "operations", {
        "four_steps": "Four steps", "unique_labels": "Unique step labels",
        "acquisitions_read_tables": "Steps 1--3 read declared tables", "final_step_computes": "Step 4 computes the result",
        "distinct_acquisitions": "Distinct acquisitions", "tables_declared": "Tables declared in the domain",
        "new_operation_id": "New operation identifier", "anchors_in_effect": "Dependency named in the effect",
        "result_type_preserved": "Result type of the L3 sibling", "sibling_same_domain": "L3 sibling in the same domain"}),
    "R4_requests": ("R4 requests", "queries", {
        "grounded": "All argument values present", "anchors": "Dependency named",
        "no_tool_name_leak": "No tool name", "no_step_label_leak": "No step label"}),
    "R5_session": ("R5 session", "operations", {
        "full_chain_completes": "Full chain completes", "no_last_false_finish_rejected": "No last: prefix \\fin{} rejected",
        "open_gap_explicit_error": "Open gap returns an error", "closed_gap_no_continuation": "Closed gap: no visible next step",
        "explicit_mode_same_answer": "Explicit stages: same answer"}),
}


def l4_build_checks(l4) -> str:
    lines = ["\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lr@{}}", "\\toprule", "Rule & Passed \\\\"]
    for key, (title, unit, names) in RULES.items():
        layer = l4["layers"][key]
        total = layer[unit]
        passed = layer["passed_per_rule"] if "passed_per_rule" in layer else {k: layer[k] for k in names}
        lines += ["\\midrule", f"\\multicolumn{{2}}{{@{{}}l}}{{\\emph{{{title}}} ({total} {unit})}} \\\\"]
        for rule, label in names.items():
            lines.append(f"{label} & {passed[rule]} \\\\")
            record("l4_build_checks", f"{key}:{rule}", passed[rule])
        record("l4_build_checks", f"{key}:total", total)
    r4 = l4["layers"]["R4_requests"]
    for name in ("words_l3", "words_l4"):
        record("l4_build_checks", f"R4:{name}_mean", r4[name]["mean"])
    for name in ("positional_similarity_l3", "positional_similarity_l4"):
        record("l4_build_checks", f"R4:{name}", r4[name]["mean_last_minus_middle_jaccard"])
    record("l4_build_checks", "catalogue_l3_mean_sub_operations", l4["catalogue"]["l3"]["mean_sub_operations_per_domain"])
    record("l4_build_checks", "catalogue_l4_mean_sub_operations", l4["catalogue"]["l4"]["mean_sub_operations_per_domain"])
    lines += ["\\bottomrule", "\\end{tabular*}"]
    return "\n".join(lines)


def main() -> None:
    l3, l4 = load(VALIDATION / "l3_validation" / "report.json"), load(VALIDATION / "l4_validation" / "report.json")
    l3q, l4q = load(DATA / "structural" / "queries.json"), load(DATA / "structural_l4" / "queries.json")
    semq, semreg = load(DATA / "semantic" / "queries.json"), load(DATA / "semantic" / "registry.json")
    sem = semantic_checks(semq, semreg)
    header = "% Generated by analysis/paper/tab_validation.py from outputs/validation and data/\n"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in (("suite_statistics", suite_statistics(l3q, l4q, semq)),
                       ("validity_checks", validity_checks(l3, l4, l3q, sem)),
                       ("certificates", certificates(l3, l4)),
                       ("l4_build_checks", l4_build_checks(l4))):
        (OUT / f"{name}.tex").write_text(header + body + "\n")
    style.DATA_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(style.DATA_DIR / "tab_validation.csv", index=False)
    print(frame.to_string())


if __name__ == "__main__":
    main()
