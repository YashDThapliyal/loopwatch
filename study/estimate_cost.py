"""Cost estimate after batch A (MAIN_PLAN.md step 3), and how many batch B tasks fit the cap.

  python -m study.estimate_cost --spent USD --rate USD_PER_HOUR --logs1 GLOB --logs4 GLOB

Generation time for batch B scales batch A's measured wall time linearly with the number of
tasks (conservative: batch B runs more requests at once). Extraction and judge time use the
rates measured in the probe test and a conservative judge prefill rate. If the estimate passes
HARD_CAP - CAP_MARGIN, tasks are dropped from the end of data/main_drop_order.json, from both
loop counts, until it fits.
"""
from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.log import read_eval_log

from study.config import BATCH_A_SIZE, CAP_MARGIN, HARD_CAP, TOKEN_POINTS

EXTRACT_TOKENS_PER_S = {1: 2600.0, 4: 875.0}  # probe test, A40, BF16, full forward pass
JUDGE_PREFILL_TOKENS_PER_S = 1000.0  # conservative for a 27B model on a 48 GB GPU
JUDGE_TOKEN_FACTOR = 1.15  # judge tokenizer vs Dory tokenizer, plus the judge's own wording
FIXED_MINUTES = {"restart_to_1_loop": 5, "extraction_setup_and_checks": 8, "judge_download_and_start": 15,
                 "copy_off_and_delete": 10}
ABLATION_REPLIES = 55
ABLATION_JUDGE_TOKENS = 55 * 8500  # ablation replies scored with all wordings (prefix shared)


@dataclass(frozen=True)
class BatchA:
    loops: int
    wall_seconds: float
    replies: int
    uncut: int
    mean_prompt: float
    mean_reasoning_capped: float  # min(reasoning tokens, last point), uncut replies


def measure(pattern: str, loops: int) -> BatchA:
    files = sorted(glob.glob(pattern))
    if len(files) != 1:
        raise ValueError(f"expected one batch A log for loops {loops}, found {files}")
    log = read_eval_log(files[0])
    from datetime import datetime
    wall = (datetime.fromisoformat(log.stats.completed_at) - datetime.fromisoformat(log.stats.started_at)).total_seconds()
    prompts, reasoning, uncut = [], [], 0
    for s in log.samples:
        calls = [e for e in s.events if e.event == "model"]
        if not calls:
            continue
        resp = calls[0].call.response
        prompts.append(len(resp["prompt_token_ids"]))
        if resp["choices"][0].get("finish_reason") == "stop":
            uncut += 1
            reasoning.append(min(len(resp["choices"][0]["token_ids"]), TOKEN_POINTS[-1]))
    return BatchA(loops, wall, len(log.samples), uncut, sum(prompts) / max(1, len(prompts)),
                  sum(reasoning) / max(1, len(reasoning)))


def estimate(spent: float, rate: float, a1: BatchA, a4: BatchA, n_rest: int) -> dict:
    hours = {
        "generation_batch_B": (a1.wall_seconds + a4.wall_seconds) * n_rest / BATCH_A_SIZE / 3600,
        "fixed": sum(FIXED_MINUTES.values()) / 60,
    }
    extract_s = ABLATION_REPLIES * 9000 / EXTRACT_TOKENS_PER_S[4]  # ablation rows, upper bound
    judge_tokens = ABLATION_JUDGE_TOKENS
    for a in (a1, a4):
        n_uncut = (a.uncut / max(1, a.replies)) * (BATCH_A_SIZE + n_rest)
        per_reply = a.mean_prompt + a.mean_reasoning_capped
        extract_s += n_uncut * per_reply / EXTRACT_TOKENS_PER_S[a.loops]
        judge_tokens += n_uncut * per_reply * JUDGE_TOKEN_FACTOR
    hours["extraction"] = extract_s / 3600
    hours["judge"] = judge_tokens / JUDGE_PREFILL_TOKENS_PER_S / 3600
    total_hours = sum(hours.values())
    return {"n_rest": n_rest, "hours": hours, "total_hours": total_hours, "estimated_total": spent + rate * total_hours}


def plan(spent: float, rate: float, a1: BatchA, a4: BatchA, drop_order: list[str]) -> dict:
    limit = HARD_CAP - CAP_MARGIN
    for n_rest in range(len(drop_order), -1, -1):
        est = estimate(spent, rate, a1, a4, n_rest)
        if est["estimated_total"] <= limit:
            return {**est, "limit": limit, "keep": drop_order[:n_rest], "drop": drop_order[n_rest:]}
    return {**estimate(spent, rate, a1, a4, 0), "limit": limit, "keep": [], "drop": drop_order,
            "note": "even batch A alone passes the cap: stop after batch A"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--spent", type=float, required=True, help="USD spent so far in this goal (balance read)")
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--logs1", required=True)
    p.add_argument("--logs4", required=True)
    p.add_argument("--out", default="analysis/main/cost_estimate.json")
    p.add_argument("--batch-b-tasks", default="data/main_tasks_batchB.jsonl")
    args = p.parse_args()
    drop_order = json.loads(Path("data/main_drop_order.json").read_text())["drop_from_end"]
    a1, a4 = measure(args.logs1, 1), measure(args.logs4, 4)
    result = {"batch_A": [a1.__dict__, a4.__dict__], "spent": args.spent, "rate": args.rate,
              **plan(args.spent, args.rate, a1, a4, drop_order)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    keep = set(result["keep"])
    records = [json.loads(line) for line in Path("data/main_tasks.jsonl").read_text().splitlines() if line.strip()]
    batch_b = [r for r in records if r["batch"] == "B" and r["task_id"] in keep]
    Path(args.batch_b_tasks).write_text("".join(json.dumps(r) + "\n" for r in batch_b))
    print(json.dumps({k: v for k, v in result.items() if k not in ("keep",)}, indent=1))


if __name__ == "__main__":
    main()
