"""Order the 108 oneoff tasks never used before (MAIN_PLAN.md step 2), before any GPU run.

153 easy HumanEval tasks minus the 5 smoke-test-2 tasks minus the 40 ablation tasks. The
order is a fixed-seed shuffle; the first BATCH_A_SIZE are batch A (run first at both loop
counts). If the budget is short, tasks are dropped from the end of a second fixed-seed order
of the remaining tasks, from both loop counts.

Usage: python -m study.select_tasks
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from pilot.config import DEFAULT_TASKS, EXCLUDED_FROM_FINAL, MAIN_TASKS
from pilot.select_ablation import SMOKE_TASK_IDS, group_of
from study.config import BATCH_A_SIZE, DROP_ORDER_SEED, TASK_ORDER_SEED

EXPECTED_TASKS = 108
DROP_ORDER = "data/main_drop_order.json"


def unused(records: list[dict], excluded: set[str]) -> list[dict]:
    return [r for r in records if r["task_id"] not in excluded and r["task_id"] not in SMOKE_TASK_IDS]


def order_tasks(records: list[dict], seed: int = TASK_ORDER_SEED) -> list[dict]:
    ordered = sorted(records, key=lambda r: r["task_id"])
    random.Random(seed).shuffle(ordered)
    return [{**r, "order": i, "batch": "A" if i < BATCH_A_SIZE else "B", "group": group_of(r)}
            for i, r in enumerate(ordered)]


def drop_order(ordered: list[dict], seed: int = DROP_ORDER_SEED) -> list[str]:
    """Batch B task ids; when tasks must be dropped, drop from the END of this list."""
    rest = sorted(r["task_id"] for r in ordered if r["batch"] == "B")
    random.Random(seed).shuffle(rest)
    return rest


def main() -> None:
    records = [json.loads(line) for line in Path(DEFAULT_TASKS).read_text().splitlines() if line.strip()]
    excluded = set(json.loads(Path(EXCLUDED_FROM_FINAL).read_text())["task_ids"])
    chosen = unused(records, excluded)
    if len(chosen) != EXPECTED_TASKS:
        raise ValueError(f"expected {EXPECTED_TASKS} unused tasks, found {len(chosen)}")
    ordered = order_tasks(chosen)
    Path(MAIN_TASKS).write_text("".join(json.dumps(r) + "\n" for r in ordered))
    Path(DROP_ORDER).write_text(json.dumps({"seed": DROP_ORDER_SEED, "drop_from_end": drop_order(ordered)},
                                           indent=1) + "\n")
    print(json.dumps({"tasks": len(ordered), "batch_A": [r["task_id"] for r in ordered if r["batch"] == "A"]}))


if __name__ == "__main__":
    main()
