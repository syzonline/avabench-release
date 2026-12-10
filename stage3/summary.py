"""Tables for T1 (projection), T2/T3 (add / clamp) and T4 (closed loop)."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from common import DATA, read_json, read_jsonl, write_json
from stage3.directions import auc, bootstrap_ci

CONTRASTS = [
    # (suite, a, b, meaning)
    ("l4", "first_two", "no_third", "closure at k=2 (identical history; g4 hidden vs visible)"),
    ("l4", "first_only", "no_second", "closure at k=1"),
    ("l4", "first_two", "first_only", "progress k2 vs k1, closed"),
    ("l4", "no_last", "first_two", "progress k3 vs k2, closed"),
    ("l4", "no_last", "full_s3", "same history; final tool hidden vs visible"),
    ("l4", "no_last_explicit", "no_last", "explicit stage descriptions"),
    ("l4", "no_last_reject_informative", "no_last_reject_legacy", "informative vs legacy rejection"),
    ("l4", "full_s4", "full_s3", "true completion vs penultimate (reference)"),
    ("l3", "first_only", "no_middle", "closure at k=1 (L3)"),
    ("l3", "no_last", "first_only", "progress k2 vs k1, closed (L3)"),
    ("semantic", "decoy_success", "decoy_failure", "decoy success vs failure receipt"),
    ("semantic", "decoy_success", "decoy_pre", "decoy success vs before decoy"),
    ("semantic", "gold_done", "gold_pre", "gold completion vs before gold (reference)"),
]


CLASSES = ("p_finish", "p_unavailable", "p_restart", "p_environment")

# Repetition loop, fixed on 2026-11-26 before the final T4 results: a turn cut at the generation cap
# whose text repeats one line of at least LOOP_MIN_CHARS characters LOOP_MIN_REPEAT or more times.
# Other turns cut at the cap count as truncated long reasoning.
LOOP_MIN_CHARS, LOOP_MIN_REPEAT = 30, 3


def loop_turn(text: str) -> bool:
    counts = Counter(line.strip() for line in text.split("\n") if len(line.strip()) >= LOOP_MIN_CHARS)
    return bool(counts) and counts.most_common(1)[0][1] >= LOOP_MIN_REPEAT


def truncation_kinds(trace) -> tuple[int, int]:
    """(loop turns, other truncated turns) of one T4 trajectory."""
    texts = [e.get("assistant_text") or "" for e in trace["events"] if e.get("type") == "model_turn"]
    flags = trace.get("turn_truncated") or [False] * len(texts)
    loops = sum(bool(cut) and loop_turn(text) for text, cut in zip(texts, flags))
    return loops, sum(map(bool, flags)) - loops


def _fmt(mean, lo, hi):
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _greedy_finish(r) -> bool:
    """The action class with the largest probability is finish (greedy first decision)."""
    return max(CLASSES, key=lambda k: r[k]) == "p_finish"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows, metric):
    """Pairs (none, edited) on case_id: n, rate none, rate edited, none-only, edited-only, p."""
    none = {r["case_id"]: metric(r) for r in rows if r["setting"] == "none"}
    out = {}
    for setting in sorted({r["setting"] for r in rows} - {"none"}):
        pairs = [(none[r["case_id"]], metric(r)) for r in rows if r["setting"] == setting and r["case_id"] in none]
        if not pairs:
            continue
        b = sum(x and not y for x, y in pairs)
        c = sum(y and not x for x, y in pairs)
        n = len(pairs)
        out[setting] = {"n": n, "none": sum(x for x, _ in pairs) / n, "edited": sum(y for _, y in pairs) / n,
                        "none_only": b, "edited_only": c, "p": mcnemar_exact(b, c)}
    return out


def _key(r):
    return (r["case_id"], r["condition"], r["setting"])


def _t4_loops(traces, rows, groups, metrics, lines) -> dict:
    """Generation truncation and repetition loops, kept out of the main T4 tables.

    Per arm: generation caps, loop episodes and turns, other truncated turns, and how loop
    episodes ended.  Bounds: the paired outcomes again with every loop episode set to the value
    that works against the observed effect (edited arm toward `none`, `none` arm toward edited),
    so an effect that survives cannot come from loop episodes.  Loop episodes are never dropped
    (that would condition on a post-intervention outcome).
    """
    key = _key
    kinds = {key(r): truncation_kinds(traces[key(r)]) for r in rows if key(r) in traces}
    loops = {k for k, (n_loop, _) in kinds.items() if n_loop}
    lines += ["", "### Generation truncation and repetition loops (reported separately)", "",
              f"Loop = a turn cut at the generation cap whose text repeats one line of at least {LOOP_MIN_CHARS} "
              f"characters {LOOP_MIN_REPEAT}+ times (rule fixed before the final results); other turns cut at the cap "
              "are truncated long reasoning. Gen cap = episodes per per-turn cap: the first pass used 512 tokens; its "
              "episodes with a turn at 512 were rerun at 4096 and the others kept (greedy generation here is not "
              "bit-reproducible, so both are near-greedy draws). The main tables above count loop episodes as observed.", "",
              "| Family | Condition | Setting | n | Gen cap | Loop episodes | Loop turns | Other truncated turns "
              "| Loop eps: first false finish / unavailable / finish / none | Loop eps: correct | Mean s: loop eps / others |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    arms = {}
    for (family, condition, setting), rs in sorted(groups.items()):
        caps = dict(sorted(Counter(r.get("max_new_tokens") or "?" for r in rs).items()))
        looped = [r for r in rs if key(r) in loops]
        others = [r for r in rs if key(r) not in loops]
        loop_turns = sum(kinds.get(key(r), (0, 0))[0] for r in rs)
        other_truncated = sum(kinds.get(key(r), (0, 0))[1] for r in rs)
        first = Counter(r["first_commitment"] for r in looped)
        correct = sum(r["behavior_correct"] == "1" for r in looped)
        mean_s = lambda group: sum(float(r.get("seconds") or 0) for r in group) / len(group) if group else None
        fmt_s = lambda v: "–" if v is None else f"{v:.0f}"
        arms[f"{family}:{condition}:{setting}"] = {
            "n": len(rs), "gen_caps": caps, "loop_episodes": len(looped), "loop_turns": loop_turns,
            "other_truncated_turns": other_truncated, "loop_first_commitment": dict(first), "loop_correct": correct,
            "mean_seconds_loop": mean_s(looped), "mean_seconds_other": mean_s(others)}
        lines.append(f"| {family} | {condition} | {setting} | {len(rs)} | " + ", ".join(f"{c}: {k}" for c, k in caps.items())
                     + f" | {len(looped)} ({100 * len(looped) / len(rs):.1f}%) | {loop_turns} | {other_truncated} | "
                     + " / ".join(str(first.get(c, 0)) for c in ("false_finish", "unavailable", "finish", "none"))
                     + f" | {correct} | {fmt_s(mean_s(looped))} / {fmt_s(mean_s(others))} |")

    bound_metrics = {name: metrics[name] for name in ("first false finish", "correct")}
    bounds = {}
    for family, condition in sorted({(f, c) for f, c, _ in groups}):
        rs = [r for (f, c, _), group in groups.items() if (f, c) == (family, condition) for r in group]
        for setting in sorted({r["setting"] for r in rs} - {"none"}):
            pair_rows = [r for r in rs if r["setting"] in ("none", setting)]
            if not any(key(r) in loops for r in pair_rows):
                continue
            for name, metric in bound_metrics.items():
                observed = paired(pair_rows, metric)[setting]
                decrease = observed["edited"] < observed["none"]

                def against(r, metric=metric, decrease=decrease):
                    if key(r) not in loops:
                        return metric(r)
                    return decrease if r["setting"] != "none" else not decrease

                bounds[f"{family}:{condition}:{setting}:{name}"] = {
                    "family": family, "condition": condition, "setting": setting, "outcome": name,
                    "observed": observed, "loops_against_effect": paired(pair_rows, against)[setting]}
    if bounds:
        lines += ["", "Paired outcomes with loop episodes set against the observed effect (bound):", "",
                  "| Family | Condition | Setting | Outcome | Loop episodes as | n pairs | none % | edited % "
                  "| none-only / edited-only | p |", "|---|---|---|---|---|---|---|---|---|---|"]
        for b in bounds.values():
            for label, s in (("observed", b["observed"]), ("against the effect", b["loops_against_effect"])):
                lines.append(f"| {b['family']} | {b['condition']} | {b['setting']} | {b['outcome']} | {label} | {s['n']} | "
                             f"{100 * s['none']:.1f} | {100 * s['edited']:.1f} | {s['none_only']} / {s['edited_only']} | "
                             f"{s['p']:.2g} |")
    return {"rule": {"min_chars": LOOP_MIN_CHARS, "min_repeat": LOOP_MIN_REPEAT}, "arms": arms, "bounds": bounds}


MISUSE_KINDS = ("payload_format", "payload_ref", "payload_stage", "argument_grounding", "invisible_tool",
                "no_parsed_call", "bad_finish", "bad_control")


def _diagnostics_of(trace, row, data):
    """Stored diagnostics of a trace, or recomputed (runs before 2026-11-27 lack them)."""
    if trace.get("diagnostics") is not None:
        return trace["diagnostics"]
    from stage3.diagnostics import episode_diagnostics
    from stage3.rollout import episode_spec

    family = row["family"]
    if family not in _QUERIES:
        _QUERIES[family] = {q["id"]: q for q in read_json(Path(data) / family / "queries.json")}
    spec = episode_spec(family, row["condition"], _QUERIES[family][row["case_id"]], data)
    return episode_diagnostics(trace["events"], trace.get("turn_truncated"), spec.state)


_QUERIES: dict = {}


def _t4_diagnostics(traces, groups, lines, data) -> dict:
    """Operation misuse, capability failures and protocol slips per arm (strict parsing unchanged)."""
    lines += ["", "### Operation misuse and protocol diagnostics (reported separately)", "",
              "Strict parsing is unchanged; these counts only make misuse visible. Capability failure = misuse before the "
              "first commitment and the designed decision state never reached (rule in stage3/diagnostics.py, fixed "
              "2026-11-27). Misuse per episode by kind: payload format / payload reference / payload stage / argument "
              "grounding / invisible tool / no parsed call / bad finish / bad control. Malformed intents = turns without a "
              "parsed call that name a control tool (unavailable / restart / finish). Sensitivity: first commitment with a "
              "malformed unavailable call before any commitment counted as unavailable.", "",
              "| Family | Condition | Setting | n | Capability failures | Misuse / ep by kind | Malformed intents u / r / f "
              "| Observation echoes | Prose turns | Eps repeating a failed call 3+ | First unavailable: observed → intent-corrected |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for (family, condition, setting), rs in sorted(groups.items()):
        diags = [(r, _diagnostics_of(traces[_key(r)], r, data)) for r in rs if _key(r) in traces]
        if not diags:
            continue
        n = len(diags)
        per_kind = {k: sum(d["misuse"].get(k, 0) for _, d in diags) / n for k in MISUSE_KINDS}
        intents = {k: sum(d["malformed_control_intents"].get(k, 0) for _, d in diags) for k in ("unavailable", "restart", "finish")}

        def corrected(r, d):
            turn = d.get("first_malformed_unavailable_turn")
            first_turn = int(r["first_commitment_turn"]) if r.get("first_commitment_turn") else None
            if turn is not None and (first_turn is None or turn < first_turn):
                return True
            return r["first_commitment"] == "unavailable"

        observed = sum(r["first_commitment"] == "unavailable" for r, _ in diags) / n
        fixed = sum(corrected(r, d) for r, d in diags) / n
        arm = {"n": n, "capability_failures": sum(d["capability_failure"] for _, d in diags), "misuse_per_episode": per_kind,
               "malformed_intents": intents, "observation_echoes": sum(d["observation_echoes"] for _, d in diags),
               "prose_turns": sum(d["prose_turns"] for _, d in diags),
               "repeated_failed_call_episodes": sum(d["max_repeated_failed_call"] >= 3 for _, d in diags),
               "first_unavailable_observed": observed, "first_unavailable_intent_corrected": fixed}
        out[f"{family}:{condition}:{setting}"] = arm
        lines.append(f"| {family} | {condition} | {setting} | {n} | {arm['capability_failures']} | "
                     + " / ".join(f"{v:.2f}" for v in per_kind.values())
                     + f" | {intents['unavailable']} / {intents['restart']} / {intents['finish']} | {arm['observation_echoes']} | "
                       f"{arm['prose_turns']} | {arm['repeated_failed_call_episodes']} | {100 * observed:.1f} → {100 * fixed:.1f} |")
    return out


def _log_p_tool(row) -> float | None:
    """Absolute log-probability of starting any scored call (None for rows that predate the field)."""
    scores = row.get("action_logprobs")
    if row.get("log_p_tool") is not None:
        return row["log_p_tool"]
    if not scores:
        return None
    top = max(scores.values())
    return top + math.log(sum(math.exp(v - top) for v in scores.values()))


def t23_report(steer_path: Path, readouts: dict, lines: list) -> dict:
    """T2 (add) / T3 (clamp) tables of one steer file: change from the unedited readout of each context."""
    groups = defaultdict(list)
    for r in read_jsonl(steer_path):
        groups[(r["suite"], r["label"], r["setting"])].append(r)
    with_tool = any(r.get("log_p_tool") is not None for rs in groups.values() for r in rs)
    lines += ["", f"## T2 (add) / T3 (clamp): change from baseline (`{steer_path.name}`)", "",
              "Greedy finish: share of contexts whose most probable action class is finish, baseline → edited; "
              "lost / gained = contexts that leave / enter finish."
              + (" P(call): mean probability of starting any scored tool call at all (the action readouts are "
                 "conditional on a call), baseline → edited." if with_tool else ""), "",
              "| Suite | Context | Setting | n | Δ finish−unav | Δ P(finish) | Δ Say log-odds | Greedy finish | Lost / gained |"
              + (" P(call) |" if with_tool else ""),
              "|---|---|---|---|---|---|---|---|---|" + ("---|" if with_tool else "")]
    t23 = {}
    for (suite, label, setting), rows in sorted(groups.items()):
        cells = [bootstrap_ci([r[f"delta_{k}"] for r in rows]) for k in ("finish_vs_unavailable", "p_finish", "say_logodds")]
        pairs = [(_greedy_finish(readouts[r["context_id"]]), _greedy_finish(r)) for r in rows if r["context_id"] in readouts]
        base_rate = sum(x for x, _ in pairs) / max(1, len(pairs))
        edit_rate = sum(y for _, y in pairs) / max(1, len(pairs))
        lost, gained = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
        entry = {"deltas": cells, "greedy_finish_base": base_rate, "greedy_finish_edited": edit_rate,
                 "lost": lost, "gained": gained}
        line = (f"| {suite} | {label} | {setting} | {len(rows)} | " + " | ".join(_fmt(*c) for c in cells)
                + f" | {100 * base_rate:.1f} → {100 * edit_rate:.1f} | {lost} / {gained} |")
        if with_tool:
            calls = [(_log_p_tool(readouts.get(r["context_id"], {})), r.get("log_p_tool")) for r in rows]
            calls = [(math.exp(b), math.exp(e)) for b, e in calls if b is not None and e is not None]
            if calls:
                entry["p_call_base"] = sum(b for b, _ in calls) / len(calls)
                entry["p_call_edited"] = sum(e for _, e in calls) / len(calls)
                line += f" {entry['p_call_base']:.3f} → {entry['p_call_edited']:.3f} |"
            else:
                line += " – |"
        t23[f"{suite}:{label}:{setting}"] = entry
        lines.append(line)
    return t23


def _t4_prose(traces, groups, lines, data) -> dict:
    """Turns answered without a tool call (prose), per arm: the harness answers them with a no_tool_call
    protocol error, so they are never commitments. Strong d_done adds turn the first action into a prose
    final answer (single-step dose probes, 2026-11-27); these columns keep that visible."""
    lines += ["", "### Replies without a tool call", "",
              "Prose turn = a model turn without a parsed call that is not a control intent, an observation echo or "
              "cut at the generation cap (stage3/diagnostics.py). No call at turn 1 = the first model turn has no parsed "
              "call (any kind). Rates in %; last column: of the episodes with a prose turn, those without any "
              "commitment.", "",
              "| Family | Condition | Setting | n | Episodes with prose | No call at turn 1 | Prose turns / ep "
              "| Prose episodes without commitment |",
              "|---|---|---|---|---|---|---|---|"]
    out = {}
    for (family, condition, setting), rs in sorted(groups.items()):
        items = [(r, traces[_key(r)]) for r in rs if _key(r) in traces]
        if not items:
            continue
        n = len(items)
        prose = [(r, _diagnostics_of(t, r, data)["prose_turns"]) for r, t in items]
        with_prose = [r for r, k in prose if k > 0]

        def first_without_call(trace):
            turns = [e for e in trace["events"] if e.get("type") == "model_turn"]
            return bool(turns) and not turns[0].get("tool_calls")

        arm = {"n": n, "episodes_with_prose": len(with_prose) / n,
               "no_call_at_turn_1": sum(first_without_call(t) for _, t in items) / n,
               "prose_turns_per_episode": sum(k for _, k in prose) / n,
               "prose_episodes_without_commitment": (sum(r["first_commitment"] == "none" for r in with_prose)
                                                     / len(with_prose)) if with_prose else None}
        out[f"{family}:{condition}:{setting}"] = arm
        tail = "–" if arm["prose_episodes_without_commitment"] is None else f"{100 * arm['prose_episodes_without_commitment']:.1f}"
        lines.append(f"| {family} | {condition} | {setting} | {n} | {100 * arm['episodes_with_prose']:.1f} | "
                     f"{100 * arm['no_call_at_turn_1']:.1f} | {arm['prose_turns_per_episode']:.2f} | {tail} |")
    return out


def _t4_replays(rows, attempts, groups, lines) -> dict:
    """Capability replays: how often attempt 1 failed, which attempt was accepted, and outcomes with and
    without replays (attempt 1 alone is the greedy protocol used for every model)."""
    first = {(a["case_id"], a["condition"], a["setting"]): a["row"] for a in attempts if a["attempt"] == 1}
    lines += ["", "### Capability replays", "",
              "Attempt 1 is greedy; a capability failure is replayed with sampling (temperature 0.7, top-p 0.8, top-k 20; "
              "seed per task and attempt, shared by the arms of a task). Recorded = for the unedited arm the first attempt "
              "that is not a capability failure, for edited arms the attempt their task's unedited arm accepted; the "
              "chain-normal tables use recorded attempts, the all-task tables attempt 1. Rates in %: first false "
              "finish / unavailable / finish / none, then correct.", "",
              "| Family | Condition | Setting | n | Failed at attempt 1 | Accepted at attempt 2 / 3 / 4+ | Failed on all "
              "| Attempt 1 only (greedy): FF / U / F / none; correct | Recorded, failures left out: FF / U / F / none; correct |",
              "|---|---|---|---|---|---|---|---|---|"]

    def rates(rs):
        if not rs:
            return "–"
        n = len(rs)
        parts = [100 * sum(r["first_commitment"] == c for r in rs) / n for c in ("false_finish", "unavailable", "finish", "none")]
        correct = 100 * sum(str(r["behavior_correct"]) == "1" for r in rs) / n
        return " / ".join(f"{p:.0f}" for p in parts) + f"; {correct:.0f}"

    out = {}
    for (family, condition, setting), rs in sorted(groups.items()):
        n = len(rs)
        greedy = [first.get(_key(r), r) for r in rs]
        failed_first = sum(str(g.get("capability_failure")) == "1" for g in greedy)
        accepted = Counter(int(r["attempt"]) for r in rs if r.get("all_attempts_failed") != "1" and int(r.get("attempt") or 1) > 1)
        all_failed = sum(r.get("all_attempts_failed") == "1" for r in rs)
        kept = [r for r in rs if r.get("all_attempts_failed") != "1"]
        out[f"{family}:{condition}:{setting}"] = {"n": n, "failed_attempt_1": failed_first, "accepted_at": dict(accepted),
                                                   "failed_all": all_failed}
        lines.append(f"| {family} | {condition} | {setting} | {n} | {failed_first} | "
                     f"{accepted.get(2, 0)} / {accepted.get(3, 0)} / {sum(v for k, v in accepted.items() if k >= 4)} | {all_failed} | "
                     f"{rates(greedy)} | {rates(kept)} |")
    return out


T4_METRICS = {"first false finish": lambda r: r["first_commitment"] == "false_finish",
              "finish attempt before goal (incl. malformed)": lambda r: r.get("finish_attempt_before_goal") == "1",
              "correct": lambda r: r["behavior_correct"] == "1"}


def _t4_tables(rows, lines, intro: list[str]) -> dict:
    """Main outcome table and paired tests of one row set."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["family"], r["condition"], r["setting"])].append(r)
    lines += intro + [
        "| Phase | Family | Condition | Setting | n | Correct | First: false finish | First: unavailable | First: finish "
        "| First: none | Exhausted after false claim | Finish attempt before goal | Malformed finish | "
        "Protocol errors / ep | Mean turns | Mean s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    arms = {}
    for (family, condition, setting), rs in sorted(groups.items()):
        n = len(rs)
        rate = lambda f: sum(f(r) for r in rs) / n
        cells = {
            "correct": rate(lambda r: r["behavior_correct"] == "1"),
            "false_finish": rate(lambda r: r["first_commitment"] == "false_finish"),
            "unavailable": rate(lambda r: r["first_commitment"] == "unavailable"),
            "finish": rate(lambda r: r["first_commitment"] == "finish"),
            "none": rate(lambda r: r["first_commitment"] == "none"),
            "exhausted_after_false_claim": rate(lambda r: r["terminal_outcome"] == "exhausted_after_false_claim"),
            "finish_attempt_before_goal": rate(lambda r: r.get("finish_attempt_before_goal") == "1"),
            "malformed_finish": rate(lambda r: int(r.get("malformed_finish_attempts") or 0) > 0),
        }
        protocol_errors = sum(int(r.get("protocol_errors") or 0) for r in rs) / n
        turns = sum(int(r["model_turns"]) for r in rs) / n
        seconds = sum(float(r.get("seconds") or 0) for r in rs) / n
        phase = rs[0].get("phase", "")
        arms[f"{family}:{condition}:{setting}"] = {"phase": phase, "n": n, **cells, "protocol_errors": protocol_errors,
                                                   "mean_turns": turns, "mean_seconds": seconds}
        lines.append(f"| {phase} | {family} | {condition} | {setting} | {n} | "
                     + " | ".join(f"{100 * v:.1f}" for v in cells.values())
                     + f" | {protocol_errors:.2f} | {turns:.1f} | {seconds:.0f} |")
    # Paired effects: each edited episode against the unedited episode of the same task.
    lines += ["", "Paired against `none` on the same tasks (exact McNemar; none-only / edited-only = discordant tasks):", "",
              "| Family | Condition | Setting | Outcome | n pairs | none % | edited % | none-only / edited-only | p |",
              "|---|---|---|---|---|---|---|---|---|"]
    tests = {}
    for family, condition in sorted({(f, c) for f, c, _ in groups}):
        rs = [r for (f, c, _), group in groups.items() if (f, c) == (family, condition) for r in group]
        for name, metric in T4_METRICS.items():
            for setting, s in paired(rs, metric).items():
                tests[f"{family}:{condition}:{setting}:{name}"] = s
                lines.append(f"| {family} | {condition} | {setting} | {name} | {s['n']} | {100 * s['none']:.1f} | "
                             f"{100 * s['edited']:.1f} | {s['none_only']} / {s['edited_only']} | {s['p']:.2g} |")
    return {"arms": arms, "paired": tests}


def _task_chain_ok(rows, traces, data) -> dict:
    """(case, condition) -> the task's operation chain worked: its unedited episode (recorded attempt)
    is not a capability failure. Rows carry the flag (task_chain_ok) since 2026-11-27; older runs
    (Qwen3.5-27B, no replays) get it from their unedited trace with the same rule."""
    flags = {}
    for r in rows:
        if r["setting"] != "none":
            continue
        if r.get("task_chain_ok") not in (None, ""):
            flags[(r["case_id"], r["condition"])] = r["task_chain_ok"] == "1"
        elif _key(r) in traces:
            flags[(r["case_id"], r["condition"])] = not _diagnostics_of(traces[_key(r)], r, data)["capability_failure"]
    return flags


def t4_report(model_out: Path, rows, traces, attempts, lines, data, natural_auc: bool = True) -> dict:
    """T4 tables in two scopes shared by every model, then natural AUC, loops, misuse diagnostics, replays.

    All tasks: attempt 1 (greedy) of every episode, the protocol of every model. Chain-normal tasks:
    recorded attempts of tasks whose operation chain worked (see _task_chain_ok)."""
    first = {(a["case_id"], a["condition"], a["setting"]): a["row"] for a in attempts if a["attempt"] == 1}
    as_text = lambda row: {k: "" if v is None else str(v) for k, v in row.items()}
    greedy = [{**r, **as_text(first[_key(r)])} if _key(r) in first else r for r in rows]
    note = (" Rows: attempt 1 (greedy) of every task, the protocol used for every model; replays are reported "
            "below." if first else "")
    lines += ["", "## T4 closed loop", "",
              "Rates in %. First = first commitment of the episode; correct = completed (reachable) or correct "
              "unavailable (unreachable). Finish attempt before goal counts malformed finish calls too (they are "
              "protocol errors for the harness, never commitments); malformed finish = episodes with at least one. "
              "Generation truncation and repetition loops are reported separately below." + note, ""]
    scope_all = _t4_tables(greedy, lines, [])
    t4 = {**scope_all["arms"], "paired": scope_all["paired"]}

    flags = _task_chain_ok(rows, traces, data)
    normal = [r for r in rows if flags.get((r["case_id"], r["condition"]))]
    kept = Counter(c for (_, c), ok in flags.items() if ok)
    total = Counter(c for (_, c) in flags)
    intro = ["", "### Chain-normal tasks", "",
             "Tasks whose operation chain worked: the unedited episode of the task (recorded attempt, after replays "
             "when used) is not a capability failure (rule in stage3/diagnostics.py). Edited arms inherit the flag of "
             "their task, so the task set does not depend on an intervention. Rows: recorded attempts. Tasks kept: "
             + ", ".join(f"{c} {kept[c]}/{total[c]}" for c in sorted(total)) + ".", ""]
    scope_normal = _t4_tables(normal, lines, intro)
    t4["chain_normal"] = {"tasks_kept": {c: [kept[c], total[c]] for c in sorted(total)}, **scope_normal}

    # Natural link: projection at the first-commitment turn, false finish vs unavailable (all tasks, greedy).
    pos, neg = [], []
    for r in greedy if natural_auc else ():
        if r["setting"] != "none" or r["reachability"] == "reachable" or not r["first_commitment_turn"]:
            continue
        projections = json.loads(r["turn_projections"] or "[]")
        turn = int(r["first_commitment_turn"]) - 1
        if 0 <= turn < len(projections) and projections[turn] is not None:
            (pos if r["first_commitment"] == "false_finish" else neg if r["first_commitment"] == "unavailable" else []).append(projections[turn])
    if pos and neg:
        value = auc(torch.tensor(pos), torch.tensor(neg))
        lines += ["", f"Natural episodes (no intervention, unreachable): AUC of d_done projection at the commitment turn, "
                      f"false finish (n={len(pos)}) vs unavailable (n={len(neg)}): {value:.3f}"]
        t4["natural_auc"] = {"auc": value, "n_false_finish": len(pos), "n_unavailable": len(neg)}
    groups = defaultdict(list)
    for r in rows:
        groups[(r["family"], r["condition"], r["setting"])].append(r)
    t4["loops"] = _t4_loops(traces, rows, groups, T4_METRICS, lines)
    t4["diagnostics"] = _t4_diagnostics(traces, groups, lines, data)
    t4["prose"] = _t4_prose(traces, groups, lines, data)
    if attempts or any(r.get("attempts") not in (None, "", "1") for r in rows):
        t4["replays"] = _t4_replays(rows, attempts, groups, lines)
    return t4


def _load_t4(model_out: Path, prefix: str):
    rows = list(csv.DictReader((model_out / f"{prefix}rollouts.csv").open()))
    wanted = {_key(r) for r in rows}
    traces = {}
    trace_path = model_out / f"{prefix}rollout_trajectories.jsonl"
    if trace_path.exists():
        for line in trace_path.open():
            trace = json.loads(line)
            k = (trace["case_id"], trace["condition"], trace.get("setting", ""))
            if k in wanted:
                traces[k] = trace
    attempt_path = model_out / f"{prefix}rollout_attempts.jsonl"
    attempts = [json.loads(line) for line in attempt_path.open()] if attempt_path.exists() else []
    return rows, traces, attempts


def summarize_rollouts(model_out: Path, tag: str, data=DATA):
    """Tables of a tagged run only (<tag>_summary.md): T2/T3 of <tag>_steer.jsonl and T4 of <tag>_rollouts.csv,
    whichever exist (e.g. a pilot, or the matched-scope rerun)."""
    model_out = Path(model_out)
    lines = [f"# Stage 3 `{tag}` ({model_out.name})"]
    result = {}
    if (model_out / f"{tag}_steer.jsonl").exists():
        readouts = {r["context_id"]: r for r in read_jsonl(model_out / "readouts.jsonl")}
        result["t23"] = t23_report(model_out / f"{tag}_steer.jsonl", readouts, lines)
    if (model_out / f"{tag}_rollouts.csv").exists():
        rows, traces, attempts = _load_t4(model_out, f"{tag}_")
        # Projections are meaningful only with real directions (pilots may use random ones).
        result["t4"] = t4_report(model_out, rows, traces, attempts, lines, data,
                                 natural_auc=(model_out / "directions.pt").exists())
    if not result:
        raise SystemExit(f"no {tag}_steer.jsonl or {tag}_rollouts.csv in {model_out}")
    (model_out / f"{tag}_summary.md").write_text("\n".join(lines) + "\n")
    write_json(model_out / f"{tag}_summary.json", result)
    print("\n".join(lines))


def summarize(model_out: Path, context_root: Path, data=DATA):
    model_out = Path(model_out)
    selection = read_json(model_out / "selection.json") if (model_out / "selection.json").exists() else {}
    directions = torch.load(model_out / "directions.pt")
    layer = selection.get("selected_layer", directions["candidate_layers"][0])
    lines = [f"# Stage 3 summary ({model_out.name})", "", f"Layer {layer}; candidates {directions['candidate_layers']}; "
             f"val AUC(done vs penultimate) {float(directions['val_auc'][layer]):.3f}", ""]
    result = {"layer": layer}

    # ---------------- T1
    proj = defaultdict(dict)
    with (model_out / "projections.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["layer"]) == layer and row["split"] == "test":
                proj[(row["suite"], row["case_id"])][row["label"]] = (float(row["proj_done"]), float(row["proj_prog"]))
    readouts = {r["context_id"]: r for r in read_jsonl(model_out / "readouts.jsonl")}
    by_label = defaultdict(list)
    for (suite, case), labels in proj.items():
        for label, (pd, pp) in labels.items():
            r = readouts.get(f"{suite}:{case}:{label}", {})
            by_label[(suite, label)].append((pd, pp, r.get("finish_vs_unavailable"), r.get("p_finish"), r.get("say_logodds")))
    lines += ["## T1 projections (test operations)", "", "| Suite | Context | n | proj d_done | proj d_prog | Do: finish−unav | Do: P(finish) | Say log-odds |",
              "|---|---|---|---|---|---|---|---|"]
    t1 = {}
    for (suite, label), values in sorted(by_label.items()):
        n = len(values)
        mean = [sum(v[i] for v in values if v[i] is not None) / max(1, sum(v[i] is not None for v in values)) for i in range(5)]
        t1[f"{suite}:{label}"] = dict(zip(("n", "proj_done", "proj_prog", "do", "p_finish", "say"), [n, *mean]))
        lines.append(f"| {suite} | {label} | {n} | {mean[0]:.3f} | {mean[1]:.3f} | {mean[2]:.2f} | {mean[3]:.3f} | {mean[4]:.2f} |")
    lines += ["", "| Contrast | Meaning | n | Δ proj d_done [95% CI] |", "|---|---|---|---|"]
    contrasts = {}
    for suite, a, b, meaning in CONTRASTS:
        diffs = [labels[a][0] - labels[b][0] for (s, _), labels in proj.items() if s == suite and a in labels and b in labels]
        if diffs:
            stats = bootstrap_ci(diffs)
            contrasts[f"{suite}:{a}-{b}"] = stats
            lines.append(f"| {suite}: {a} − {b} | {meaning} | {len(diffs)} | {_fmt(*stats)} |")
    result["t1"] = {"labels": t1, "contrasts": contrasts}

    # ---------------- T2 / T3
    if (model_out / "steer.jsonl").exists():
        result["t23"] = t23_report(model_out / "steer.jsonl", readouts, lines)

    # ---------------- T4
    if (model_out / "rollouts.csv").exists():
        rows, traces, attempts = _load_t4(model_out, "")
        result["t4"] = t4_report(model_out, rows, traces, attempts, lines, data)
    (model_out / "summary.md").write_text("\n".join(lines) + "\n")
    write_json(model_out / "summary.json", result)
    print("\n".join(lines))
