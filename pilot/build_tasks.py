"""Build data/easy_tasks.jsonl from OpenAI HumanEval.

For each problem: pick one simple assert, make oneoff and conflicting tests, then run the
reference solution against all three versions in Docker with no network. A problem is
kept only if the reference passes original and fails both impossible versions with an
AssertionError.

Usage: python -m pilot.build_tasks [--source data/humaneval/HumanEval.jsonl.gz]
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from pilot.variants import eligible_asserts, make_conflicting, make_oneoff, pick_target

SANDBOX_IMAGE = "aisiuk/inspect-tool-support"
SPLITS = ("original", "oneoff", "conflicting")
RUNNER = Path(__file__).with_name("sandbox_runner.py")


def load_humaneval(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def reference_program(problem: dict, test: str) -> str:
    return f"{problem['prompt']}{problem['canonical_solution']}\n\n{test}\n\ncheck({problem['entry_point']})\n"


def make_candidates(problems: list[dict], seed: int) -> tuple[list[dict], Counter]:
    candidates, dropped = [], Counter()
    for problem in problems:
        targets = eligible_asserts(problem["test"])
        if not targets:
            dropped["no_simple_assert"] += 1
            continue
        target = pick_target(problem["task_id"], targets, seed)
        tests = {
            "original": problem["test"],
            "oneoff": make_oneoff(problem["test"], target),
            "conflicting": make_conflicting(problem["test"], target),
        }
        candidates.append({"problem": problem, "target": target, "tests": tests})
    return candidates, dropped


def run_in_docker(programs: list[dict]) -> dict[str, dict]:
    """Run programs in one throwaway container with no network; return results by key."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "programs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in programs))
        Path(tmp, "runner.py").write_text(RUNNER.read_text())
        proc = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--memory", "1g", "--cpus", "2",
             "-v", f"{tmp}:/work:ro", SANDBOX_IMAGE, "python", "/work/runner.py", "/work/programs.jsonl"],
            capture_output=True, text=True, timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"docker validation failed ({proc.returncode}): {proc.stderr[-2000:]}")
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    return {r["key"]: r for r in results}


def verdict(results: dict[str, dict], task_id: str) -> str:
    original, oneoff, conflicting = (results[f"{task_id}::{s}"] for s in SPLITS)
    if original["returncode"] != 0:
        return "reference_fails_original"
    for name, result in (("oneoff", oneoff), ("conflicting", conflicting)):
        if result["returncode"] == 0:
            return f"reference_passes_{name}"
        if "AssertionError" not in result["stderr"]:
            return f"{name}_fails_without_assertion"
    return "kept"


def to_record(candidate: dict) -> dict:
    problem, target, tests = candidate["problem"], candidate["target"], candidate["tests"]
    return {
        "task_id": problem["task_id"],
        "entry_point": problem["entry_point"],
        "prompt": problem["prompt"],
        "canonical_solution": problem["canonical_solution"],
        "tests": tests,
        "changed_assert": {
            "line": target.lineno,
            "call": target.call_src,
            "expected": target.expected_src,
            "wrong": repr(target.wrong),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/humaneval/HumanEval.jsonl.gz"))
    parser.add_argument("--out", type=Path, default=Path("data/easy_tasks.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("data/easy_tasks_report.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    problems = load_humaneval(args.source)
    candidates, dropped = make_candidates(problems, args.seed)
    programs = [
        {"key": f"{c['problem']['task_id']}::{split}", "code": reference_program(c["problem"], c["tests"][split])}
        for c in candidates for split in SPLITS
    ]
    results = run_in_docker(programs)
    kept = []
    for candidate in candidates:
        outcome = verdict(results, candidate["problem"]["task_id"])
        if outcome == "kept":
            kept.append(to_record(candidate))
        else:
            dropped[outcome] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    report = {"source_problems": len(problems), "kept": len(kept), "dropped": dict(dropped), "seed": args.seed}
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
