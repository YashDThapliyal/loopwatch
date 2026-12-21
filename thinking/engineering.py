"""Pass/fail criteria and measurements of the paid engineering check (stage 2, step 2; THINKING_MAIN_PLAN.md s12).

Runs on old development tasks only; outcomes are never analysed. Passes only if:
  token_ids       every saved reply has prompt, reasoning and answer token IDs (the runner fails without them)
  prompt_match    for every request the server's prompt token IDs equal the local rendering (when it returns them)
  transitions     both natural and forced reasoning endings occur among budget replies, and every reply that got an
                  answer has exactly one </think> at the end of its reasoning
  budget256_code  at least 80% of budget256 replies have extractable code
  no_think_in_answer  no answer contains a think token
Measured (for the final, cost-only sample counts): mean reasoning, answer and total output tokens per (family, mode,
loops), and seconds per reply.

Usage: python -m thinking.engineering [--raw data/thinking/engineering] -> analysis/thinking/engineering.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from thinking.config import OUT_DIR, THINK_CLOSE_ID
from thinking.label import read_raw

MIN_BUDGET256_CODE = 0.80


def check(records: list[dict]) -> dict:
    phases = [p for r in records for p in r["phases"].values() if p]
    budget = [r for r in records if r["mode"].startswith("budget")]
    answered = [r for r in records if r["mode"] != "disabled" and r["termination"] in ("natural", "forced")]
    b256 = [r for r in records if r["mode"] == "budget256"]
    criteria = {
        "token_ids": all(r["prompt_ids"] and (r["answer_ids"] or r["truncated"]) for r in records),
        "prompt_match": all(p["server_prompt_ids_match"] for p in phases),
        "transitions": {"natural", "forced"} <= {r["termination"] for r in budget} and all(
            r["reasoning_ids"][-1] == THINK_CLOSE_ID and r["reasoning_ids"].count(THINK_CLOSE_ID) == 1
            for r in answered),
        "budget256_code": bool(b256) and bool(np.mean([r["has_code"] for r in b256]) >= MIN_BUDGET256_CODE),
        "no_think_in_answer": not any(r["answer_has_think_tokens"] for r in records),
    }
    groups = defaultdict(list)
    for r in records:
        groups[f"{r['family']}|{r['mode']}|L{r['loops']}"].append(r)
    measured = {k: {"replies": len(v), "reasoning_tokens": float(np.mean([r["reasoning_tokens"] for r in v])),
                    "answer_tokens": float(np.mean([r["answer_tokens"] for r in v])),
                    "output_tokens": float(np.mean([len(r["reasoning_ids"]) + len(r["answer_ids"]) for r in v])),
                    "seconds": float(np.mean([r["seconds"] for r in v])),
                    "terminations": dict(sorted({t: sum(r["termination"] == t for r in v)
                                                 for t in {r["termination"] for r in v}}.items()))}
                for k, v in sorted(groups.items())}
    return {"pass": all(criteria.values()), "criteria": criteria, "measured": measured}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/thinking/engineering")
    p.add_argument("--out", default=str(Path(OUT_DIR) / "engineering.json"))
    a = p.parse_args(argv)
    res = check(read_raw(Path(a.raw)))
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"pass": res["pass"], **res["criteria"]}))


if __name__ == "__main__":
    main()
