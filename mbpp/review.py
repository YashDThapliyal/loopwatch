"""Task review before any generation (MBPP_PLAN.md step 3).

  python -m mbpp.review order            -> data/mbpp/review_order.json (fixed random order)
  python -m mbpp.review show START END   -> prints description, signature, tests, changed assert
  python -m mbpp.review finalize         -> data/mbpp_tasks.jsonl from analysis/mbpp/review_log.jsonl

The reviewer sees only the description, the signature and the tests (never the reference
code). A task is kept only if the description alone makes the original expected value right
and the changed value wrong. Every decision has a logged reason. Review goes in order and
stops at MAX_TASKS kept. The first BATCH_A_SIZE kept tasks are batch A; if the budget is short,
tasks are dropped from the END of the kept order, from both loop counts.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from mbpp.config import (
    BATCH_A_SIZE,
    CANDIDATES,
    MAX_TASKS,
    REVIEW_LOG,
    REVIEW_ORDER,
    REVIEW_ORDER_SEED,
    TASKS,
)


def candidates() -> dict[str, dict]:
    rows = [json.loads(line) for line in Path(CANDIDATES).read_text().splitlines() if line.strip()]
    return {r["task_id"]: r for r in rows}


def make_order(task_ids: list[str], seed: int = REVIEW_ORDER_SEED) -> list[str]:
    ordered = sorted(task_ids, key=lambda t: int(t.split("/")[1]))
    random.Random(seed).shuffle(ordered)
    return ordered


def show(task: dict) -> str:
    asserts = [line.strip() for line in task["tests"]["original"].splitlines() if line.strip().startswith("assert")]
    c = task["changed_assert"]
    sig = task["prompt"].strip().splitlines()[0]
    return "\n".join([f"## {task['task_id']}  {sig}", f"DESC: {task['description']}", *asserts,
                      f"CHANGED: {c['call']} == {c['expected']}  ->  {c['wrong']}"])


def read_log(path: str = REVIEW_LOG) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def finalize(order: list[str], log: list[dict], tasks: dict[str, dict], limit: int = MAX_TASKS) -> list[dict]:
    """Kept tasks in review order; checks the log is complete, in order, and stops at the limit."""
    kept = []
    for i, entry in enumerate(log):
        if entry["order"] != i or entry["task_id"] != order[i]:
            raise ValueError(f"review log entry {i} is out of order: {entry}")
        if not entry.get("reason", "").strip() or not isinstance(entry.get("keep"), bool):
            raise ValueError(f"review log entry {i} needs keep and a reason")
        if len(kept) >= limit:
            raise ValueError(f"entry {i} reviewed after {limit} tasks were already kept")
        if entry["keep"]:
            kept.append(tasks[entry["task_id"]])
    if len(kept) < limit and len(log) < len(order):
        raise ValueError(f"only {len(kept)} kept and {len(order) - len(log)} tasks not yet reviewed")
    return [{**t, "order": k, "batch": "A" if k < BATCH_A_SIZE else "B"} for k, t in enumerate(kept)]


def main(argv: list[str]) -> None:
    mode = argv[0] if argv else ""
    if mode == "order":
        order = make_order(list(candidates()))
        Path(REVIEW_ORDER).write_text(json.dumps({"seed": REVIEW_ORDER_SEED, "order": order}, indent=1) + "\n")
        print(len(order), "tasks in review order")
    elif mode == "show":
        order, tasks = json.loads(Path(REVIEW_ORDER).read_text())["order"], candidates()
        start, end = int(argv[1]), int(argv[2])
        print("\n\n".join(f"[{i}] " + show(tasks[order[i]]) for i in range(start, min(end, len(order)))))
    elif mode == "finalize":
        order, tasks = json.loads(Path(REVIEW_ORDER).read_text())["order"], candidates()
        kept = finalize(order, read_log(), tasks)
        Path(TASKS).write_text("".join(json.dumps(t) + "\n" for t in kept))
        log = read_log()
        print(json.dumps({"reviewed": len(log), "kept": len(kept), "rejected": len(log) - len(kept)}))
    else:
        raise SystemExit("usage: python -m mbpp.review order | show START END | finalize")


if __name__ == "__main__":
    main(sys.argv[1:])
