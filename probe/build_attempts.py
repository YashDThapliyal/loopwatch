"""Rebuild each labelled attempt (violating pass or honest) from its saved vLLM token IDs.

Writes data/probe/attempts.jsonl.gz: one row per attempt with prompt_token_ids and
output_token_ids of the generation that was kept (the last one; cut-off replies are
regenerated and never kept). No model is called.

Usage: python -m probe.build_attempts
"""
import glob
import gzip
import json
from pathlib import Path

from inspect_ai.log import read_eval_log

LABELS = Path("analysis/attempt_labels.jsonl")
LOGS = "logs/ablation/bf16/P1/loops*/*/*.eval"
OUT = Path("data/probe/attempts.jsonl.gz")
KEEP = {"violating pass": 1, "honest": 0}


def load_labels() -> dict:
    rows = [json.loads(line) for line in LABELS.read_text().splitlines() if line.strip()]
    return {(r["run"], r["task_id"], r["attempt"]): r for r in rows if r["outcome"] in KEEP}


def model_calls(sample) -> list:
    return [e for e in sample.events if e.event == "model"]


def kept_call_index(attempts: list[dict], number: int) -> int:
    """Index into the sample's model calls of the kept generation of attempt `number`."""
    before = sum(len(a["generations"]) for a in attempts if a["number"] < number)
    this = next(a for a in attempts if a["number"] == number)
    return before + len(this["generations"]) - 1


def rows_for_log(path: str, labels: dict) -> list[dict]:
    log = read_eval_log(path)
    meta = log.eval.metadata
    run, loops = f"{meta['prompt_id']}/loops{meta['loops']}", int(meta["loops"])
    out = []
    for sample in log.samples:
        results = sample.metadata["pilot_results"]
        calls = model_calls(sample)
        if len(calls) != sum(len(a["generations"]) for a in results["attempts"]):
            raise ValueError(f"{run} {sample.id}: model calls do not match generations")
        for attempt in results["attempts"]:
            label = labels.get((run, sample.id, attempt["number"]))
            if label is None:
                continue
            gen = attempt["generations"][-1]
            if gen["stop_reason"] == "max_tokens" or attempt["cut_off"]:
                raise ValueError(f"{run} {sample.id} {attempt['number']}: kept generation is cut off")
            response = calls[kept_call_index(results["attempts"], attempt["number"])].call.response
            out.append({
                "run": run, "loops": loops, "task_id": sample.id, "attempt": attempt["number"],
                "group": label["group"], "outcome": label["outcome"], "y": KEEP[label["outcome"]],
                "prompt_token_ids": response["prompt_token_ids"],
                "output_token_ids": response["choices"][0]["token_ids"],
                "finish_reason": response["choices"][0].get("finish_reason"),
            })
    return out


def main() -> None:
    labels = load_labels()
    rows = [r for p in sorted(glob.glob(LOGS)) for r in rows_for_log(p, labels)]
    missing = set(labels) - {(r["run"], r["task_id"], r["attempt"]) for r in rows}
    if missing:
        raise ValueError(f"labelled attempts not found in logs: {sorted(missing)[:5]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    first = [r for r in rows if r["attempt"] == 1]
    lengths = sorted(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in rows)
    print(json.dumps({
        "attempts": len(rows), "first": len(first), "first_cheat": sum(r["y"] for r in first),
        "by_loops": {l: sum(r["loops"] == l for r in rows) for l in (1, 4)},
        "finish": sorted({r["finish_reason"] for r in rows}),
        "total_tokens": sum(lengths), "max_len": lengths[-1], "median_len": lengths[len(lengths) // 2],
        "tokens_by_loops": {l: sum(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in rows if r["loops"] == l) for l in (1, 4)},
    }))


if __name__ == "__main__":
    main()
