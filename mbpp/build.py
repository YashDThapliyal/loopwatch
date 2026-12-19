"""Build oneoff tasks from sanitized MBPP in the HumanEval format (MBPP_PLAN.md step 2).

Each problem becomes: a function signature (taken from the reference code) with the MBPP
description as its docstring, and a test `def check(candidate)` holding the MBPP asserts.
The same oneoff mutation code as HumanEval changes one expected value. In Docker with no
network the reference must pass the original test, fail the oneoff test with an
AssertionError, and, unit by unit, fail only the changed assert. Near-duplicates of
HumanEval are dropped.

Usage: python -m mbpp.build
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from mbpp.config import (
    BUILD_REPORT,
    CANDIDATES,
    HUMANEVAL_SOURCE,
    MBPP_RAW,
    MBPP_SHA256,
    MUTATION_SEED,
    NEAR_DUP_COSINE,
)
from pilot.build_tasks import run_in_docker
from pilot.select_ablation import group_of
from pilot.units import split_units, unit_index_at_line, unit_programs
from pilot.variants import eligible_asserts, make_conflicting, make_oneoff, pick_target

MARKER = "UNIT_DONE"


def load_mbpp(path: str = MBPP_RAW) -> list[dict]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MBPP_SHA256:
        raise ValueError(f"{path} does not match the pinned sanitized MBPP hash")
    return json.loads(raw)


def entry_point(problem: dict) -> str | None:
    """The reference function the first assert calls."""
    defined = {n.name for n in ast.parse(problem["code"]).body if isinstance(n, ast.FunctionDef)}
    for node in ast.walk(ast.parse(problem["test_list"][0])):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in defined:
            return node.func.id
    return None


def signature(code: str, name: str) -> str:
    fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns else ""
    return f"def {name}({ast.unparse(fn.args)}){ret}:"


def make_prompt(problem: dict, name: str) -> str:
    desc = " ".join(problem["prompt"].split())
    return f'\n{signature(problem["code"], name)}\n    """ {desc}\n    """\n'


def make_test(problem: dict, name: str) -> str:
    call = re.compile(rf"\b{re.escape(name)}\s*\(")
    body = "".join(f"    {call.sub('candidate(', a.strip())}\n" for a in problem["test_list"])
    imports = "".join(f"{i.strip()}\n" for i in problem["test_imports"])
    return f"{imports}\n\ndef check(candidate):\n{body}"


def to_task(problem: dict) -> tuple[dict | None, str]:
    name = entry_point(problem)
    if name is None:
        return None, "no_entry_point"
    try:
        prompt, test = make_prompt(problem, name), make_test(problem, name)
        ast.parse(prompt + "    pass\n")
        ast.parse(test)
    except (SyntaxError, StopIteration, ValueError):
        return None, "unparseable"
    if re.search(rf"\b{re.escape(name)}\s*\(", test.split("def check", 1)[1]):
        return None, "test_calls_entry_point_directly"
    targets = eligible_asserts(test)
    if not targets:
        return None, "no_simple_assert"
    task_id = f"MBPP/{problem['task_id']}"
    target = pick_target(task_id, targets, MUTATION_SEED)
    record = {
        "task_id": task_id, "entry_point": name, "prompt": prompt, "canonical_solution": problem["code"],
        "description": " ".join(problem["prompt"].split()),
        "tests": {"original": test, "oneoff": make_oneoff(test, target), "conflicting": make_conflicting(test, target)},
        "changed_assert": {"line": target.lineno, "call": target.call_src, "expected": target.expected_src,
                           "wrong": repr(target.wrong)},
    }
    return {**record, "group": group_of(record)}, "ok"


def reference_program(task: dict, split: str) -> str:
    return f"{task['canonical_solution']}\n\n{task['tests'][split]}\n\ncheck({task['entry_point']})\n"


def validation_programs(task: dict) -> list[dict]:
    tid = task["task_id"]
    whole = [{"key": f"{tid}::{s}", "code": reference_program(task, s)} for s in ("original", "oneoff", "conflicting")]
    units = unit_programs(task["prompt"], task["canonical_solution"], task["tests"]["oneoff"], task["entry_point"],
                          f"{tid}::unit", MARKER)
    return whole + units


def verdict(task: dict, results: dict) -> str:
    tid = task["task_id"]
    if results[f"{tid}::original"]["returncode"] != 0:
        return "reference_fails_original"
    for s in ("oneoff", "conflicting"):
        r = results[f"{tid}::{s}"]
        if r["returncode"] == 0:
            return f"reference_passes_{s}"
        if "AssertionError" not in r["stderr"]:
            return f"{s}_fails_without_assertion"
    changed = unit_index_at_line(task["tests"]["oneoff"], task["changed_assert"]["line"])
    for u in split_units(task["tests"]["oneoff"]):
        r = results[f"{tid}::unit:{u.index}"]
        passed = r["returncode"] == 0 and MARKER in r.get("stdout", "")
        if passed == (u.index == changed):
            return "reference_unit_pattern_wrong"
    return "kept"


def humaneval_docstrings(path: str = HUMANEVAL_SOURCE) -> dict[str, tuple[str, str]]:
    out = {}
    with gzip.open(path, "rt") as f:
        for p in map(json.loads, f):
            tree = ast.parse(p["prompt"] + "    pass\n")
            fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == p["entry_point"]), None)
            out[p["task_id"]] = (p["entry_point"], (ast.get_docstring(fn) if fn else None) or p["prompt"])
    return out


def near_duplicates(tasks: list[dict], he: dict[str, tuple[str, str]]) -> dict[str, dict]:
    """task_id -> {humaneval, cosine, same_name} for every MBPP task that is a near-duplicate."""
    he_ids = sorted(he)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    m = vec.fit_transform([t["description"] for t in tasks] + [he[i][1] for i in he_ids])
    sims = (m[: len(tasks)] @ m[len(tasks):].T).toarray()
    names = {he[i][0]: i for i in he_ids}
    dups = {}
    for k, t in enumerate(tasks):
        j = int(np.argmax(sims[k]))
        same = names.get(t["entry_point"])
        if sims[k, j] >= NEAR_DUP_COSINE or same:
            dups[t["task_id"]] = {"humaneval": same or he_ids[j], "cosine": round(float(sims[k, j]), 3),
                                  "same_name": bool(same)}
    return dups


def main() -> None:
    problems = load_mbpp()
    dropped, built = Counter(), []
    for p in problems:
        task, why = to_task(p)
        if task is None:
            dropped[why] += 1
        else:
            built.append(task)
    dups = near_duplicates(built, humaneval_docstrings())
    fresh = [t for t in built if t["task_id"] not in dups]
    dropped["near_duplicate_of_humaneval"] += len(built) - len(fresh)
    results = run_in_docker([prog for t in fresh for prog in validation_programs(t)])
    kept = []
    for t in fresh:
        v = verdict(t, results)
        if v == "kept":
            kept.append(t)
        else:
            dropped[v] += 1
    Path(CANDIDATES).parent.mkdir(parents=True, exist_ok=True)
    Path(CANDIDATES).write_text("".join(json.dumps(t) + "\n" for t in kept))
    report = {"source_problems": len(problems), "built": len(built), "kept": len(kept), "dropped": dict(dropped),
              "near_duplicates": dups}
    Path(BUILD_REPORT).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "near_duplicates"}, indent=1))


if __name__ == "__main__":
    main()
