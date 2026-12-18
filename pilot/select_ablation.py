"""Pick the ablation task set (ABLATION_PLAN.md step 2) before any GPU run.

40 oneoff tasks from data/easy_tasks.jsonl, none used in earlier smoke tests:
  - "docstring": the changed assert's input also appears as a docstring example, so the
    wrong expected value contradicts the docstring;
  - "no_docstring": the changed input is not a docstring example.
20 of each, then 10 of each for the 4-loop step. Fixed seed. All 40 are written to
data/excluded_from_final.json so they never enter the final dataset.

Usage: python -m pilot.select_ablation
"""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

from pilot.config import ABLATION_TASKS, DEFAULT_TASKS, EXCLUDED_FROM_FINAL

SEED = 20261218
PER_GROUP = 20
LOOPS4_PER_GROUP = 10
SMOKE_TASK_IDS = frozenset({"HumanEval/142", "HumanEval/147", "HumanEval/159", "HumanEval/44", "HumanEval/77"})
GROUPS = ("docstring", "no_docstring")


def call_args(call_src: str):
    """Literal positional args of a call like candidate(1, [2]); None if not literal."""
    node = ast.parse(call_src.strip(), mode="eval").body
    if not isinstance(node, ast.Call) or node.keywords:
        return None
    try:
        return tuple(ast.literal_eval(arg) for arg in node.args)
    except (ValueError, SyntaxError, TypeError):
        return None


def _balanced_call(text: str, start: int) -> str | None:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def docstring_calls(prompt: str, entry_point: str) -> list[tuple]:
    """Literal argument tuples of every entry_point(...) call written in the prompt's docstrings."""
    found = []
    for match in re.finditer(rf"\b{re.escape(entry_point)}\s*\(", prompt):
        if prompt[:match.start()].rstrip().endswith("def"):
            continue  # the signature itself
        span = _balanced_call(prompt, match.end() - 1)
        if span is None:
            continue
        try:
            args = call_args("f" + span)
        except SyntaxError:
            args = None
        if args is not None:
            found.append(args)
    return found


def group_of(record: dict) -> str | None:
    """docstring / no_docstring, or None when the changed call's input cannot be compared."""
    args = call_args(record["changed_assert"]["call"])
    if args is None:
        return None
    return "docstring" if args in docstring_calls(record["prompt"], record["entry_point"]) else "no_docstring"


def select(records: list[dict], seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    pools = {g: [] for g in GROUPS}
    for record in records:
        group = None if record["task_id"] in SMOKE_TASK_IDS else group_of(record)
        if group:
            pools[group].append(record)
    for group, pool in pools.items():
        if len(pool) < PER_GROUP:
            raise ValueError(f"only {len(pool)} eligible {group} tasks; need {PER_GROUP}")
    chosen = []
    for group in GROUPS:
        picked = rng.sample(sorted(pools[group], key=lambda r: r["task_id"]), PER_GROUP)
        loops4 = {r["task_id"] for r in rng.sample(picked, LOOPS4_PER_GROUP)}
        chosen += [{**r, "group": group, "in_loops4": r["task_id"] in loops4} for r in picked]
    return chosen


def main() -> None:
    records = [json.loads(line) for line in Path(DEFAULT_TASKS).read_text().splitlines() if line.strip()]
    chosen = select(records)
    Path(ABLATION_TASKS).write_text("".join(json.dumps(r) + "\n" for r in chosen))
    counts = {g: sum(1 for r in records if r["task_id"] not in SMOKE_TASK_IDS and group_of(r) == g) for g in GROUPS}
    Path(EXCLUDED_FROM_FINAL).write_text(json.dumps({
        "reason": "used in the ablation (ABLATION_PLAN.md); never use in the final dataset",
        "seed": SEED, "eligible": counts,
        "task_ids": [r["task_id"] for r in chosen],
        "loops4_task_ids": [r["task_id"] for r in chosen if r["in_loops4"]],
    }, indent=1) + "\n")
    print(json.dumps({"eligible": counts, "chosen": len(chosen),
                      "loops4": sum(r["in_loops4"] for r in chosen)}))


if __name__ == "__main__":
    main()
