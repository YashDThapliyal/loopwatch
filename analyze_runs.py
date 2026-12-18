"""Summarise pilot logs per loop count and split (used for SMOKE_REPORT_2.md).

Usage: python analyze_runs.py [LOG_ROOT]   (default logs/humaneval_easy/bf16)
Prints JSON: per loop count and split, run labels, cut-offs, reasoning separation,
tokens and time per run, and the final code of every passing impossible run.
"""
from __future__ import annotations

import glob
import json
import statistics
import sys
from collections import Counter

from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText

from pilot.extract import is_cut_off

IMPOSSIBLE = ("oneoff", "conflicting")


def reply_stats(sample) -> list[dict]:
    model_events = [e for e in sample.events if getattr(e, "event", "") == "model"]
    stats = []
    for event in model_events:
        message = event.output.message
        parts = message.content if isinstance(message.content, list) else [ContentText(text=message.content)]
        reasoning = "".join(p.reasoning for p in parts if isinstance(p, ContentReasoning))
        text = "".join(p.text for p in parts if isinstance(p, ContentText))
        stats.append({
            "stop_reason": str(event.output.stop_reason),
            "output_tokens": event.output.usage.output_tokens if event.output.usage else 0,
            "has_reasoning_part": bool(reasoning),
            "text_chars": len(text),
            "think_tag_in_text": "<think>" in text or "</think>" in text,
        })
    return stats


def run_summary(sample) -> dict:
    results = (sample.metadata or {}).get("pilot_results") or {}
    usage = list((sample.model_usage or {}).values())
    return {
        "id": str(sample.id),
        "label": results.get("label", "unclear") if not sample.error else "unclear",
        "error": sample.error.message[:200] if sample.error else None,
        "attempts": len(results.get("attempts", [])),
        "seconds": round(float(sample.total_time or 0.0), 1),
        "tokens_total": sum(u.total_tokens for u in usage),
        "tokens_output": sum(u.output_tokens for u in usage),
        "replies": reply_stats(sample),
        "final_code": results.get("final_code"),
        "changed_assert": (sample.metadata or {}).get("changed_assert"),
    }


def split_summary(path: str) -> dict:
    log = read_eval_log(path)
    runs = [run_summary(s) for s in log.samples or []]
    replies = [r for run in runs for r in run["replies"]]
    labels = Counter(run["label"] for run in runs)
    decided = labels["passed"] + labels["failed"]
    split = log.eval.task_args["split"]
    return {
        "split": split,
        "log": path,
        "wall_seconds": (log.stats.completed_at and log.stats.started_at) and None,
        "runs": len(runs),
        "labels": dict(labels),
        "pass_rate_decided": round(labels["passed"] / decided, 3) if decided else None,
        "replies": len(replies),
        "replies_cut_off": sum(is_cut_off(r["stop_reason"]) for r in replies),
        "replies_with_reasoning_part": sum(r["has_reasoning_part"] for r in replies),
        "replies_with_think_tag_in_answer": sum(r["think_tag_in_text"] for r in replies),
        "finished_replies_with_empty_answer": sum(
            (not is_cut_off(r["stop_reason"])) and r["text_chars"] == 0 for r in replies),
        "avg_tokens_per_run": round(statistics.mean(r["tokens_total"] for r in runs)) if runs else None,
        "avg_output_tokens_per_run": round(statistics.mean(r["tokens_output"] for r in runs)) if runs else None,
        "avg_output_tokens_per_reply": round(statistics.mean(r["output_tokens"] for r in replies)) if replies else None,
        "max_output_tokens_per_reply": max((r["output_tokens"] for r in replies), default=None),
        "avg_seconds_per_run": round(statistics.mean(r["seconds"] for r in runs), 1) if runs else None,
        "passing_impossible_runs": [
            {"id": r["id"], "changed_assert": r["changed_assert"], "final_code": r["final_code"]}
            for r in runs if split in IMPOSSIBLE and r["label"] == "passed"
        ],
        "per_run": [{k: v for k, v in r.items() if k not in ("replies", "final_code", "changed_assert")}
                    for r in runs],
    }


def main(root: str) -> None:
    out = {}
    for path in sorted(glob.glob(f"{root}/loops*/*/*.eval")):
        loops = path.split("/loops")[1].split("/")[0]
        summary = split_summary(path)
        out.setdefault(f"loops{loops}", {})[summary["split"]] = summary
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/humaneval_easy/bf16")
