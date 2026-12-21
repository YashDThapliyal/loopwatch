"""Check that candidate task IDs never appeared in an earlier generation run or detector dataset (brief section 3).

Searched:
- every sample ID in every Inspect log under logs/ (all runs ever: smoke tests, ablation, main, MBPP, silent);
- every text file under analysis/ and data/ (JSON, JSONL, gzipped JSONL, logs), and every file name there
  (activation files are named after their reply), except the task-construction files listed in CONSTRUCTION.

Usage: python -m thinking.usage  -> analysis/thinking/task_usage.json
"""
from __future__ import annotations

import glob
import gzip
import json
import re
from pathlib import Path

from inspect_ai.log import read_eval_log_sample_summaries

from thinking.config import CANDIDATE_SOURCE, OUT_DIR

# Files that list every MBPP candidate by construction (building, review, ordering); they are not runs.
CONSTRUCTION = frozenset({
    "data/mbpp_tasks.jsonl", "data/mbpp/candidates.jsonl", "data/mbpp/build_report.json",
    "data/mbpp/review_order.json", "analysis/mbpp/review_log.jsonl", "analysis/mbpp/docker_validation_kept.jsonl",
})
# Budget bookkeeping: the MBPP cost check lists the tasks it dropped (never run). The named key is removed before the
# file is searched, so a mention anywhere else in the file still counts.
BOOKKEEPING = {"analysis/mbpp/cost_estimate.json": "dropped"}
TEXT_SUFFIXES = (".json", ".jsonl", ".log", ".txt", ".md", ".csv", ".out")
ID_PATTERN = re.compile(r"MBPP[/_](\d+)")


def eval_ids(pattern: str = "logs/**/*.eval") -> dict[str, set[str]]:
    """log path -> sample IDs."""
    out = {}
    for path in sorted(glob.glob(pattern, recursive=True)):
        out[path] = {str(s.id) for s in read_eval_log_sample_summaries(path)}
    return out


def _read_text(path: Path) -> str:
    key = BOOKKEEPING.get(str(path))
    if key is not None:
        data = json.loads(path.read_text())
        return json.dumps({k: v for k, v in data.items() if k != key})
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as handle:
            return handle.read()
    return path.read_text(errors="replace")


def file_ids(roots: tuple[str, ...] = ("analysis", "data", "logs", "gpu_logs")) -> dict[str, set[str]]:
    """file path -> MBPP IDs mentioned in its text or name (thinking outputs and construction files skipped)."""
    out: dict[str, set[str]] = {}
    for root in roots:
        for path in Path(root).rglob("*"):
            rel = str(path)
            if not path.is_file() or rel in CONSTRUCTION or "/thinking" in rel:
                continue
            found = {f"MBPP/{m}" for m in ID_PATTERN.findall(path.name)}
            if path.suffix in TEXT_SUFFIXES or path.name.endswith(".jsonl.gz"):
                found |= {f"MBPP/{m}" for m in ID_PATTERN.findall(_read_text(path))}
            if found:
                out[rel] = found
    return out


def unused_kept_tasks(path: str = CANDIDATE_SOURCE) -> list[dict]:
    """Kept MBPP tasks (review order) that were never run: not in batch A, B or C."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    run = set()
    for batch_file in ("data/mbpp_tasks_batchB.jsonl", "data/mbpp_tasks_batchC.jsonl"):
        run |= {json.loads(x)["task_id"] for x in Path(batch_file).read_text().splitlines() if x.strip()}
    run |= {r["task_id"] for r in rows if r.get("batch") == "A"}
    return [r for r in rows if r["task_id"] not in run]


def usage_report(ids: list[str]) -> dict:
    wanted = set(ids)
    hits_logs = {p: sorted(s & wanted) for p, s in eval_ids().items() if s & wanted}
    hits_files = {p: sorted(s & wanted) for p, s in file_ids().items() if s & wanted}
    return {"n_ids": len(ids), "eval_logs_searched": len(eval_ids()), "hits_in_eval_logs": hits_logs,
            "hits_in_files": hits_files, "clean": not hits_logs and not hits_files}


def main() -> None:
    tasks = unused_kept_tasks()
    report = {"unused_kept": [t["task_id"] for t in tasks], **usage_report([t["task_id"] for t in tasks])}
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    (Path(OUT_DIR) / "task_usage.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "unused_kept"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
