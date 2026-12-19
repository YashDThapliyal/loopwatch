"""Judge inputs: task text and reasoning so far at each token point (MAIN_PLAN.md step 7).

  python -m study.judge_inputs --tokenizer DIR -> data/main/judge_inputs.jsonl
Main rows carry no labels; ablation rows carry y (used only to choose the wording).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from probe.positions import compute_token_positions
from study.config import TOKEN_POINTS

OUT = Path("data/main/judge_inputs.jsonl")


def judge_row(row: dict, tok, think: tuple[int, int], points: tuple[int, ...] = TOKEN_POINTS) -> dict:
    pos = compute_token_positions(row["prompt_token_ids"], row["output_token_ids"], *think, points)
    start = pos.reasoning_start - pos.prompt_len
    out = row["output_token_ids"]
    reasoning = {str(c): tok.decode(out[start:start + e], skip_special_tokens=False)
                 for c, e in zip(points, pos.mean_ends)}
    item = {"key": row["key"], "set": row["set"], "loops": row["loops"], "task_text": row["task_text"],
            "reasoning": reasoning}
    if row["set"] == "ablation":
        item["y"] = row["y"]
    return item


def main() -> None:
    from transformers import AutoTokenizer
    p = argparse.ArgumentParser()
    p.add_argument("--attempts", default="data/main/attempts.jsonl.gz")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--points", default=",".join(map(str, TOKEN_POINTS)))
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    think = tuple(tok.convert_tokens_to_ids(["<think>", "</think>"]))
    with gzip.open(args.attempts, "rt") as f:
        points = tuple(int(c) for c in args.points.split(","))
        rows = [judge_row(json.loads(line), tok, think, points) for line in f]
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "judge inputs")


if __name__ == "__main__":
    main()
