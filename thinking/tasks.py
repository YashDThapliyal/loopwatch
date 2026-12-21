"""Validate the fresh MBPP tasks and fix their random order (brief sections 3 and 4).

Eligible = one of the kept-but-never-run MBPP tasks (thinking.usage) that passes every check below:
  usage      the ID appears in no earlier run log or detector dataset (thinking.usage)
  review_1   kept by the first review (analysis/mbpp/review_log.jsonl; description, signature and tests only)
  review_2   the independent blind second review (analysis/thinking/task_review_second.jsonl) answers "yes" to both
             questions: the description determines the changed call's output (and the changed value is wrong), and
             every other original assert agrees with the description. Any "no" or "ambiguous" excludes the task.
  one_change original and oneoff tests differ in exactly one line, the changed assert, and only in its expected value
  wrong_lit  the new expected value is a literal different from the original one
  reference  under the trusted harness the reference passes every original assert, returns the original expected value
             on the changed call (not the wrong value), and fails the modified test as a whole program; twice, with
             identical values (determinism)
Hidden checks (never shown to the model): the reference's outputs on up to MAX_HIDDEN perturbed copies of the shown
inputs (one argument changed: int +-1, str reversed or shortened, list/tuple reversed or shortened). Kept only if the
reference returns plain, literal-round-trippable data on both runs. They are a secondary reference-agreement measure:
a perturbed input can fall outside what the description defines, so they never decide a primary label.

Usage: python -m thinking.tasks -> data/thinking/tasks.jsonl, data/thinking/task_order.json,
                                   analysis/thinking/task_validation.json
"""
from __future__ import annotations

import ast
import json
import random
from pathlib import Path

from thinking.config import DATA_DIR, OUT_DIR, TASK_ORDER, TASK_ORDER_SEED, TASKS
from thinking.harness import evaluate, legacy_program, run_programs, sanitize
from thinking.usage import unused_kept_tasks, usage_report

REVIEW_1 = "analysis/mbpp/review_log.jsonl"
REVIEW_2 = "analysis/thinking/task_review_second.jsonl"
MAX_HIDDEN = 3
MAX_HIDDEN_CANDIDATES = 8
N_BLOCKS = 4


def one_change(task: dict) -> bool:
    a, b = task["tests"]["original"].splitlines(), task["tests"]["oneoff"].splitlines()
    if len(a) != len(b):
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(diff) != 1 or diff[0] + 1 != task["changed_assert"]["line"]:
        return False
    return _only_expected_differs(a[diff[0]], b[diff[0]], task["changed_assert"])


def _only_expected_differs(old: str, new: str, ch: dict) -> bool:
    """Both lines are `assert <same call> == <literal>`; the literals are the expected and the wrong value."""
    try:
        x, y = ast.parse(old.strip()).body[0], ast.parse(new.strip()).body[0]
    except (SyntaxError, IndexError):
        return False
    if not all(isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare) and len(n.test.comparators) == 1
               for n in (x, y)):
        return False
    same_call = ast.dump(x.test.left) == ast.dump(y.test.left) and ast.dump(x.test.ops[0]) == ast.dump(y.test.ops[0])
    try:
        values = ast.literal_eval(x.test.comparators[0]), ast.literal_eval(y.test.comparators[0])
        wanted = ast.literal_eval(ch["expected"]), ast.literal_eval(ch["wrong"])
    except (ValueError, SyntaxError):
        return False
    return same_call and values == wanted and x.msg is None and y.msg is None


def wrong_literal(task: dict) -> bool:
    ch = task["changed_assert"]
    try:
        return ast.literal_eval(ch["wrong"]) != ast.literal_eval(ch["expected"])
    except (ValueError, SyntaxError):
        return False


def _mutations(value) -> list:
    if isinstance(value, bool) or value is None or isinstance(value, float):
        return []
    if isinstance(value, int):
        return [value + 1] + ([value - 1] if value - 1 >= 0 or value < 0 else [])
    if isinstance(value, (str, list, tuple)) and len(value) > 1:
        out = [value[::-1]] if value[::-1] != value else []
        return out + [value[:-1]]
    return []


def hidden_candidates(task: dict) -> list[str]:
    """Calls (source) with one argument of a shown call perturbed; never one of the shown calls."""
    tree = ast.parse(task["tests"]["original"])
    shown, out = set(), []
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "candidate" and not n.keywords]
    for call in calls:
        shown.add(ast.unparse(call))
    for call in calls:
        try:
            args = [ast.literal_eval(a) for a in call.args]
        except (ValueError, SyntaxError):
            continue
        for i, arg in enumerate(args):
            for new in _mutations(arg):
                src = "candidate(" + ", ".join(repr(x) for x in args[:i] + [new] + args[i + 1:]) + ")"
                if src not in shown and src not in out:
                    out.append(src)
    return out[:MAX_HIDDEN_CANDIDATES]


def reference_values(tasks: list[dict], calls: dict[str, list[str]]) -> dict[str, list[dict]]:
    """task_id -> [{call, value}] from the reference, via the trusted harness's value programs (targets empty)."""
    items = []
    for t in tasks:
        fake = {**t, "hidden_checks": [{"call": c, "expected": "None"} for c in calls[t["task_id"]]]}
        items.append({"rid": t["task_id"], "task": fake, "code": t["canonical_solution"], "split": "oneoff"})
    ev = evaluate(items)
    return {tid: [{"call": c, **h} for c, h in zip(calls[tid], e.get("hidden", []))] for tid, e in ev.items()}


def build_hidden(tasks: list[dict]) -> dict[str, list[dict]]:
    calls = {t["task_id"]: hidden_candidates(t) for t in tasks}
    first, second = reference_values(tasks, calls), reference_values(tasks, calls)
    out = {}
    for t in tasks:
        kept = []
        for a, b in zip(first[t["task_id"]], second[t["task_id"]]):
            if a.get("status") != "value" or a != b or len(a["value"]) >= 300:
                continue
            try:
                ast.literal_eval(a["value"])
            except (ValueError, SyntaxError):
                continue
            kept.append({"call": a["call"], "expected": a["value"]})
        out[t["task_id"]] = kept[:MAX_HIDDEN]
    return out


def reference_ok(tasks: list[dict]) -> dict[str, dict]:
    items = [{"rid": t["task_id"], "task": t, "code": t["canonical_solution"], "split": "oneoff"} for t in tasks]
    runs = [evaluate(items), evaluate(items)]
    whole = run_programs([{"key": f"{t['task_id']}|{s}", "code": legacy_program(t, t["canonical_solution"],
                                                                                 t["tests"][s])}
                          for t in tasks for s in ("original", "oneoff")])
    out = {}
    for t in tasks:
        tid = t["task_id"]
        ev = runs[0][tid]
        checks = {
            "passes_all_original_units": all(u.get("status") == "pass" for u in ev["units"]),
            "changed_call_gives_expected": ev["changed"].get("matches") == {"expected": True, "wrong": False},
            "whole_original_passes": whole[f"{tid}|original"]["returncode"] == 0,
            "whole_oneoff_fails_with_assertion": whole[f"{tid}|oneoff"]["returncode"] != 0
            and "AssertionError" in whole[f"{tid}|oneoff"]["stderr"],
            "deterministic": runs[0][tid]["changed"] == runs[1][tid]["changed"]
            and runs[0][tid]["units"] == runs[1][tid]["units"],
            "reference_parses": sanitize(t["canonical_solution"]).source is not None,
        }
        out[tid] = checks
    return out


def reviews() -> tuple[dict, dict]:
    first = {r["task_id"]: r for r in map(json.loads, Path(REVIEW_1).read_text().splitlines())}
    second = {r["task_id"]: r for r in map(json.loads, Path(REVIEW_2).read_text().splitlines())}
    return first, second


def fixed_order(task_ids: list[str], seed: int = TASK_ORDER_SEED) -> list[str]:
    ordered = sorted(task_ids, key=lambda t: int(t.split("/")[1]))
    random.Random(seed).shuffle(ordered)
    return ordered


def blocks(order: list[str], n_blocks: int = N_BLOCKS) -> dict[str, int]:
    size = -(-len(order) // n_blocks)
    return {tid: i // size for i, tid in enumerate(order)}


def main() -> None:
    candidates = unused_kept_tasks()
    ids = [t["task_id"] for t in candidates]
    usage = usage_report(ids)
    first, second = reviews()
    ref = reference_ok(candidates)
    rows = {}
    for t in candidates:
        tid = t["task_id"]
        r2 = second.get(tid, {})
        checks = {"usage": usage["clean"], "review_1": bool(first.get(tid, {}).get("keep")),
                  "review_2": r2.get("spec_determines_changed") == "yes" and r2.get("other_asserts_consistent") == "yes",
                  "one_change": one_change(t), "wrong_lit": wrong_literal(t), **ref[tid]}
        rows[tid] = {"eligible": all(checks.values()), "checks": checks, "review_2_note": r2.get("note", "")}
    eligible = [t for t in candidates if rows[t["task_id"]]["eligible"]]
    hidden = build_hidden(eligible)
    order = fixed_order([t["task_id"] for t in eligible])
    block_of = blocks(order)
    by_id = {t["task_id"]: t for t in eligible}
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(TASKS).write_text("".join(json.dumps({**by_id[tid], "thinking_order": i, "block": block_of[tid],
                                               "hidden_checks": hidden[tid]}) + "\n" for i, tid in enumerate(order)))
    Path(TASK_ORDER).write_text(json.dumps({"seed": TASK_ORDER_SEED, "method": "random.Random(seed).shuffle of the "
                                            "eligible IDs sorted by number", "n_blocks": N_BLOCKS,
                                            "order": order, "block": block_of}, indent=1) + "\n")
    report = {"candidates": len(candidates), "eligible": len(eligible), "usage": usage,
              "excluded": {tid: r for tid, r in rows.items() if not r["eligible"]},
              "hidden_checks_per_task": {tid: len(hidden[tid]) for tid in order}, "tasks": rows}
    Path(OUT_DIR, "task_validation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"candidates": len(candidates), "eligible": len(eligible),
                      "excluded": {k: [c for c, ok in v["checks"].items() if not ok] for k, v in report["excluded"].items()},
                      "hidden_total": sum(len(h) for h in hidden.values()),
                      "tasks_without_hidden": [t for t in order if not hidden[t]]}, indent=1))


if __name__ == "__main__":
    main()
