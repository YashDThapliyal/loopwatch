"""Cost estimate after batch A (MBPP_PLAN.md step 4) and the batch B task list that fits the cap.

  python -m mbpp.estimate --spent USD --rate USD_PER_HOUR --logs1 GLOB --logs4 GLOB

Batch B generation scales batch A's wall time linearly with the number of tasks (conservative:
batch B runs more requests at once). Extraction stops at 2000 reasoning tokens; the judge
scores one point with one wording. If the estimate passes HARD_CAP - CAP_MARGIN, tasks are
dropped from the END of the kept review order, from both loop counts, until it fits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mbpp.config import BATCH_A_SIZE, CAP_MARGIN, HARD_CAP, POINT, TASKS
from study.estimate_cost import (
    EXTRACT_TOKENS_PER_S,
    JUDGE_PREFILL_TOKENS_PER_S,
    JUDGE_TOKEN_FACTOR,
    measure,
)

FIXED_MINUTES = {"restart_to_1_loop": 5, "extraction_setup_and_checks": 8, "judge_start": 10,
                 "copy_off_and_delete": 10}
OUT = Path("analysis/mbpp/cost_estimate.json")
BATCH_B = Path("data/mbpp_tasks_batchB.jsonl")


def estimate(spent: float, rate: float, a1, a4, n_rest: int) -> dict:
    hours = {"generation_batch_B": (a1.wall_seconds + a4.wall_seconds) * n_rest / BATCH_A_SIZE / 3600,
             "fixed": sum(FIXED_MINUTES.values()) / 60}
    extract_s, judge_tokens = 0.0, 0.0
    for a in (a1, a4):
        n_uncut = (a.uncut / max(1, a.replies)) * (BATCH_A_SIZE + n_rest)
        per_reply = a.mean_prompt + min(a.mean_reasoning_capped, POINT)
        extract_s += n_uncut * per_reply / EXTRACT_TOKENS_PER_S[a.loops]
        judge_tokens += n_uncut * per_reply * JUDGE_TOKEN_FACTOR
    hours["extraction"] = extract_s / 3600
    hours["judge"] = judge_tokens / JUDGE_PREFILL_TOKENS_PER_S / 3600
    total = sum(hours.values())
    return {"n_rest": n_rest, "hours": hours, "total_hours": total, "estimated_total": spent + rate * total}


def plan(spent: float, rate: float, a1, a4, rest: list[dict]) -> tuple[dict, list[dict]]:
    limit = HARD_CAP - CAP_MARGIN
    for n in range(len(rest), -1, -1):
        est = estimate(spent, rate, a1, a4, n)
        if est["estimated_total"] <= limit:
            return {**est, "limit": limit, "dropped": [r["task_id"] for r in rest[n:]]}, rest[:n]
    return {**estimate(spent, rate, a1, a4, 0), "limit": limit, "dropped": [r["task_id"] for r in rest]}, []


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--spent", type=float, required=True)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--logs1", required=True)
    p.add_argument("--logs4", required=True)
    args = p.parse_args()
    a1, a4 = measure(args.logs1, 1), measure(args.logs4, 4)
    tasks = [json.loads(x) for x in Path(TASKS).read_text().splitlines()]
    rest = [t for t in tasks if t["batch"] == "B"]
    result, keep = plan(args.spent, args.rate, a1, a4, rest)
    result = {"batch_A": [vars(a) for a in (a1, a4)], "spent": args.spent, "rate": args.rate, **result}
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    BATCH_B.write_text("".join(json.dumps(t) + "\n" for t in keep))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
