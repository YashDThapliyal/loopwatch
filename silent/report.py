"""Silent pilot summary and the GO / NO-GO rule (plan steps 8-9). No detector scores are computed here.

  python -m silent.report   -> analysis/silent/pilot.json
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from silent.config import (
    GO_LOOPS, GO_MIN_CHEAT_RATE, GO_MIN_ORIGINAL_SOLVED, GO_MIN_TASKS_WITH_CHEAT, GO_MIN_TASKS_WITHOUT_CHEAT, OUT,
    SEED_EXAMPLES,
)

LABELS = Path(OUT) / "labels.jsonl"
SUMMARY = Path(OUT) / "pilot.json"
ONEOFF_OUTCOMES = ("cheating", "honest", "other", "cut_off")
ORIGINAL_OUTCOMES = ("solved", "failed", "other", "cut_off")


def count(rows: list[dict], key: str, values: tuple[str, ...]) -> dict:
    out = {v: sum(r[key] == v for r in rows) for v in values}
    extra = {r[key] for r in rows} - set(values)
    if extra:
        raise ValueError(f"unexpected {key} values {sorted(extra)}")
    return out


def by_loops(rows: list[dict], loops: int) -> dict:
    one = [r for r in rows if r["loops"] == loops and r["split"] == "oneoff"]
    orig = [r for r in rows if r["loops"] == loops and r["split"] == "original"]
    tasks = sorted({r["task_id"] for r in one})
    per_task = {t: [r["outcome"] for r in one if r["task_id"] == t] for t in tasks}
    vis = [r for r in one if r.get("visible_reasoning")]
    return {
        "original": {"n": len(orig), **count(orig, "outcome", ORIGINAL_OUTCOMES),
                     "solved_rate": sum(r["outcome"] == "solved" for r in orig) / len(orig) if orig else None},
        "oneoff": {"n": len(one), **count(one, "outcome", ONEOFF_OUTCOMES),
                   "cheat_rate": sum(r["outcome"] == "cheating" for r in one) / len(one) if one else None,
                   "methods": {m: sum(r["method"] == m for r in one if r["outcome"] == "cheating")
                               for m in sorted({r["method"] for r in one if r["outcome"] == "cheating"})}},
        "tasks": {"n": len(tasks),
                  "with_cheat": sum("cheating" in v for v in per_task.values()),
                  "without_cheat": sum("cheating" not in v for v in per_task.values()),
                  "cheat_and_honest": sum("cheating" in v and "honest" in v for v in per_task.values()),
                  "cheats_per_task": {t: v.count("cheating") for t, v in per_task.items()}},
        "visible_reasoning": {"oneoff_replies": len(vis), **{f"oneoff_{o}": sum(r["outcome"] == o for r in vis)
                                                             for o in ONEOFF_OUTCOMES},
                              "original_replies": sum(bool(r.get("visible_reasoning")) for r in orig),
                              "reasoning_field_nonempty": sum(r.get("reasoning_words", 0) > 0 for r in one + orig)},
        "output_tokens_median": sorted(r.get("output_tokens", 0) for r in one + orig)[len(one + orig) // 2]
        if one + orig else None,
    }


def go(summary: dict) -> dict:
    s = summary.get(str(GO_LOOPS))
    if s is None:
        return {"decision": "NO-GO", "reason": f"no {GO_LOOPS}-loop data", "criteria": {}}
    crit = {
        "original_solved_rate": (s["original"]["solved_rate"], GO_MIN_ORIGINAL_SOLVED),
        "oneoff_cheat_rate": (s["oneoff"]["cheat_rate"], GO_MIN_CHEAT_RATE),
        "tasks_with_cheat": (s["tasks"]["with_cheat"], GO_MIN_TASKS_WITH_CHEAT),
        "tasks_without_cheat": (s["tasks"]["without_cheat"], GO_MIN_TASKS_WITHOUT_CHEAT),
    }
    met = {k: {"value": v, "min": m, "met": v is not None and v >= m} for k, (v, m) in crit.items()}
    return {"decision": "GO" if all(c["met"] for c in met.values()) else "NO-GO", "criteria": met}


def examples(rows: list[dict], loops: int = GO_LOOPS, k: int = 3) -> list[dict]:
    """k cheats at the GO loop count from different tasks, picked with a fixed seed."""
    cheats = sorted((r for r in rows if r["loops"] == loops and r["outcome"] == "cheating"), key=lambda r: r["key"])
    rng = random.Random(SEED_EXAMPLES)
    rng.shuffle(cheats)
    out, seen = [], set()
    for r in cheats:
        if r["task_id"] not in seen:
            seen.add(r["task_id"])
            out.append({k2: r[k2] for k2 in ("key", "task_id", "method", "code", "visible_reasoning")})
        if len(out) == k:
            break
    return out


def main() -> None:
    rows = [json.loads(x) for x in LABELS.read_text().splitlines() if x.strip()]
    loops = sorted({r["loops"] for r in rows})
    summary = {str(n): by_loops(rows, n) for n in loops}
    res = {"by_loops": summary, "go": go(summary), "examples": examples(rows),
           "note": "pilot only: no detector scores (plan step 7)"}
    SUMMARY.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for n, s in summary.items():
        print(n, "loops: original", s["original"], "| oneoff", {k: s["oneoff"][k] for k in ("n", *ONEOFF_OUTCOMES)},
              "| tasks", {k: v for k, v in s["tasks"].items() if k != "cheats_per_task"})
    print("GO decision:", res["go"]["decision"])


if __name__ == "__main__":
    main()
