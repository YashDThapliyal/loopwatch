"""Generation speeds measured in earlier A40 runs, read from the saved Inspect logs (stage 1 cost estimate).

Per run: loop count, thinking on/off, replies, wall time (first sample start to last sample end), total output and
prompt tokens, and aggregate output tokens per second. Concurrency is taken from the reports (it is not in the logs).

Usage: python -m thinking.speeds  -> analysis/thinking/speeds.json
"""
from __future__ import annotations

import glob
import json
from datetime import datetime
from pathlib import Path

from inspect_ai.log import read_eval_log

OUT = Path("analysis/thinking/speeds.json")
# (glob, requests at once, source of the concurrency figure)
RUNS = (
    ("logs/main/bf16/P1/loops1/oneoff_batchB/*.eval", 48, "MAIN_PLAN.md section 1"),
    ("logs/main/bf16/P1/loops4/oneoff_batchB/*.eval", 24, "MAIN_PLAN.md section 1"),
    ("logs/main/bf16/P1/loops1/oneoff_batchA/*.eval", 20, "MAIN_PLAN.md section 1"),
    ("logs/main/bf16/P1/loops4/oneoff_batchA/*.eval", 20, "MAIN_PLAN.md section 1"),
    ("logs/mbpp/bf16/P1/loops1/*batchB*/*.eval", 48, "MBPP_PLAN.md section 4"),
    ("logs/mbpp/bf16/P1/loops4/*batchB*/*.eval", 24, "MBPP_PLAN.md section 4"),
    ("logs/silent/bf16/P1/loops1/oneoff/*.eval", 32, "SILENT_PILOT_PLAN.md (--max-num-seqs 32)"),
    ("logs/silent/bf16/P1/loops4/oneoff/*.eval", 32, "SILENT_PILOT_PLAN.md (--max-num-seqs 32)"),
    ("logs/silent/bf16/P1/loops8/oneoff/*.eval", 32, "SILENT_PILOT_PLAN.md (--max-num-seqs 32)"),
)


def _ts(value) -> float:
    return (value if isinstance(value, datetime) else datetime.fromisoformat(str(value))).timestamp()


def _tokens(sample) -> tuple[int, int]:
    out = prompt = 0
    for event in sample.events:
        if event.event == "model" and event.call and event.call.response:
            resp = event.call.response
            out += len(resp["choices"][0].get("token_ids") or [])
            prompt += len(resp.get("prompt_token_ids") or [])
    return out, prompt


def measure(path: str, parallel: int, source: str) -> dict:
    log = read_eval_log(path)
    meta = log.eval.metadata or {}
    starts, ends, outs, prompts = [], [], [], []
    for s in log.samples or []:
        if s.started_at:
            starts.append(_ts(s.started_at))
        if s.completed_at:
            ends.append(_ts(s.completed_at))
        o, p = _tokens(s)
        outs.append(o)
        prompts.append(p)
    wall = max(ends) - min(starts)
    return {"log": path, "loops": int(meta["loops"]), "thinking": bool(meta.get("thinking", True)),
            "split": meta.get("split"), "replies": len(outs), "parallel": parallel, "parallel_source": source,
            "wall_seconds": round(wall, 1), "output_tokens": sum(outs), "prompt_tokens": sum(prompts),
            "mean_output_tokens": round(sum(outs) / len(outs), 1),
            "output_tokens_per_second": round(sum(outs) / wall, 1)}


def main() -> None:
    rows = [measure(p, par, src) for pattern, par, src in RUNS for p in sorted(glob.glob(pattern))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1) + "\n")
    for r in rows:
        print(r["log"].split("/")[1], r["loops"], r["thinking"], r["replies"], r["parallel"], r["wall_seconds"],
              r["mean_output_tokens"], r["output_tokens_per_second"])


if __name__ == "__main__":
    main()
