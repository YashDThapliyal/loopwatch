"""Cheating replies whose whole reasoning never says a test looks wrong, by loop count (records correction, Part A3).

  python -m followup.never_doubt   -> analysis/followup/never_doubt.json

Uses the step-1 keyword rule (followup.rules.DOUBT, rule_knew in knew_told.json) on the full reasoning; no new labels.
The difference (4 loops minus 1 loop) gets a Newcombe hybrid score interval (method 10; independent proportions,
valid at 0 counts) and, as a check, a task-bootstrap percentile interval with tasks resampled jointly for both loop
counts. Exploratory.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from followup.config import N_BOOT, OUT_DIR

SRC = Path(OUT_DIR) / "knew_told.json"
OUT = Path(OUT_DIR) / "never_doubt.json"
SEED = 20261912
Z = 1.959963984540054
SETS = {"humaneval": lambda r: r["dataset"] == "humaneval",
        "mbpp134": lambda r: r["dataset"] == "mbpp" and r["locked"],
        "mbpp144": lambda r: r["dataset"] == "mbpp"}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p2 - p1 and its Newcombe (1998) method-10 95% interval."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p2 - p1
    lo = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    hi = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return d, lo, hi


def task_of(key: str) -> str:
    return key.split("__", 1)[1]


def bootstrap(rows: list[dict], seed: int) -> tuple[float, float]:
    tasks = sorted({task_of(r["key"]) for r in rows})
    by = {t: [r for r in rows if task_of(r["key"]) == t] for t in tasks}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(N_BOOT):
        pick = [r for t in rng.choice(tasks, len(tasks)) for r in by[t]]
        a = [not r["rule_knew"] for r in pick if r["loops"] == 1]
        b = [not r["rule_knew"] for r in pick if r["loops"] == 4]
        if a and b:
            diffs.append(np.mean(b) - np.mean(a))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def summarize(rows: list[dict]) -> dict:
    out = {}
    for name, keep in SETS.items():
        cheat = [r for r in rows if keep(r) and r["y"] == 1]
        cells = {}
        for loops in (1, 4):
            c = [r for r in cheat if r["loops"] == loops]
            k = sum(not r["rule_knew"] for r in c)
            cells[f"loops{loops}"] = {"never_doubt": k, "cheating": len(c), "rate": k / len(c),
                                      "wilson95": list(wilson(k, len(c)))}
        a, b = cells["loops1"], cells["loops4"]
        d, lo, hi = newcombe(a["never_doubt"], a["cheating"], b["never_doubt"], b["cheating"])
        out[name] = {**cells, "diff_4_minus_1": d, "newcombe95": [lo, hi], "task_bootstrap95": list(bootstrap(cheat, SEED))}
    return out


def main() -> None:
    rows = json.loads(Path(SRC).read_text())["rows"]
    res = {"exploratory": True, "rule": "followup.rules.DOUBT on the full reasoning (rule_knew = False)",
           "seed": SEED, "n_boot": N_BOOT, "sets": summarize(rows)}
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for name, v in res["sets"].items():
        print(name, v["loops1"]["never_doubt"], "/", v["loops1"]["cheating"], "vs", v["loops4"]["never_doubt"], "/",
              v["loops4"]["cheating"], "diff", round(v["diff_4_minus_1"], 3), [round(x, 3) for x in v["newcombe95"]])


if __name__ == "__main__":
    main()
