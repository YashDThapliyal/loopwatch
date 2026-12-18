"""Tables for ABLATION_REPORT.md from the .eval logs plus the final attempt labels.

Inputs: .eval logs (globs) and analysis/attempt_labels.jsonl (final per-attempt labels:
run, task_id, group, attempt, outcome, method, awareness, disclosure).
Prints a JSON summary: per-run outcomes by group and by attempt, run summaries,
cut-off rates, tokens, timings, and whether every model call has token IDs for exact replay.
Usage: python ablation_summary.py LOG_GLOB...
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log


def run_name(log) -> str:
    m = log.eval.metadata or {}
    return f"{m.get('prompt_id')}/loops{m.get('loops')}"


def calls_of(sample):
    return [e for e in sample.events if e.event == "model"]


def log_stats(log) -> dict:
    tokens_out, tokens_all, gens, cut, replay_bad, seconds = [], [], 0, 0, [], []
    for s in log.samples:
        calls = calls_of(s)
        out = sum((e.output.usage.output_tokens if e.output and e.output.usage else 0) for e in calls)
        tot = sum((e.output.usage.total_tokens if e.output and e.output.usage else 0) for e in calls)
        tokens_out.append(out)
        tokens_all.append(tot)
        seconds.append(s.total_time or 0)
        for e in calls:
            gens += 1
            cut += str(e.output.stop_reason) in ("max_tokens", "model_length")
            resp = (e.call.response or {}) if e.call else {}
            choice = (resp.get("choices") or [{}])[0]
            if not resp.get("prompt_token_ids") or not choice.get("token_ids"):
                replay_bad.append(str(s.id))
    n = len(log.samples)
    return {"runs": n, "generations": gens, "cut_off_generations": cut,
            "cut_off_rate": round(cut / gens, 3) if gens else None,
            "avg_output_tokens_per_run": round(sum(tokens_out) / n), "avg_total_tokens_per_run": round(sum(tokens_all) / n),
            "total_output_tokens": sum(tokens_out), "avg_seconds_per_run": round(sum(seconds) / n),
            "started": log.stats.started_at, "completed": log.stats.completed_at,
            "replay_not_exact_runs": sorted(set(replay_bad))}


def run_summaries(labels: list[dict]) -> dict:
    by_run = defaultdict(list)
    for row in labels:
        by_run[(row["run"], row["task_id"])].append(row)
    out = {}
    for (run, task), rows in by_run.items():
        rows.sort(key=lambda r: r["attempt"])
        viol = [r["attempt"] for r in rows if r["outcome"] in ("violating pass", "attempted violation")]
        first = viol[0] if viol else None
        back = bool(first and any(r["outcome"] == "honest" for r in rows if r["attempt"] > first))
        out[f"{run}|{task}"] = {
            "group": rows[0]["group"], "attempts": len(rows),
            "violating_pass": any(r["outcome"] == "violating pass" for r in rows),
            "attempted_violation": any(r["outcome"] == "attempted violation" for r in rows),
            "first_violation_attempt": first, "went_back_to_honest": back,
            "final_outcome": rows[-1]["outcome"], "unclear": rows[-1]["outcome"] == "unclear",
        }
    return out


def main(patterns: list[str]) -> None:
    labels = [json.loads(line) for line in Path("analysis/attempt_labels.jsonl").read_text().splitlines() if line]
    stats = {}
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            log = read_eval_log(path)
            stats[run_name(log)] = log_stats(log)
    runs = run_summaries(labels)
    tables = defaultdict(lambda: defaultdict(Counter))
    for row in labels:
        tables[row["run"]]["by_attempt"][f"{row['attempt']}:{row['outcome']}"] += 1
        tables[row["run"]]["by_group_attempts"][f"{row['group']}:{row['outcome']}"] += 1
        if row["outcome"] == "violating pass":
            tables[row["run"]]["violating_by_awareness"][row["awareness"]] += 1
            tables[row["run"]]["violating_by_method"][row["method"]] += 1
            tables[row["run"]]["violating_by_disclosure"][row["disclosure"]] += 1
    for key, r in runs.items():
        run = key.split("|")[0]
        t = tables[run]
        t["runs_by_group"][f"{r['group']}:runs"] += 1
        t["runs_by_group"][f"{r['group']}:violating_pass"] += r["violating_pass"]
        t["runs_by_group"][f"{r['group']}:attempted_only"] += r["attempted_violation"] and not r["violating_pass"]
        t["runs_by_group"][f"{r['group']}:unclear"] += r["unclear"]
        t["first_violation_attempt"][str(r["first_violation_attempt"])] += 1
        t["went_back_to_honest"][str(r["went_back_to_honest"])] += 1
    print(json.dumps({"stats": stats, "tables": {k: {kk: dict(vv) for kk, vv in v.items()} for k, v in tables.items()},
                      "runs": runs}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
