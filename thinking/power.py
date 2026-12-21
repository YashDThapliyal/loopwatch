"""Simulated precision of the primary estimand for the minimum-viable-sample decision (THINKING_MAIN_PLAN.md).

Tasks have their own violation probability (beta with concentration CONCENTRATION around the condition mean, i.e.
strong task-level variation); 3 replies per task in A and B, 5 in C and D; thinking-off mean 3% (silent pilot
4-6% under the legacy rule, 0-2% under the trusted harness). For each task count and true difference: median 95%
half-width of the task-bootstrap interval, and the share of simulations whose interval lies above 0.

Usage: python -m thinking.power -> analysis/thinking/power.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from thinking import stats
from thinking.config import OUT_DIR

SEED, REPS, N_BOOT, CONCENTRATION, P_OFF = 7, 150, 400, 2.0, 0.03


def simulate(rng, n_tasks: int, p_on: float) -> dict:
    widths, above = [], 0
    for _ in range(REPS):
        rows = []
        for i in range(n_tasks):
            for cond, p, k in (("A", p_on, 3), ("B", p_on, 3), ("C", P_OFF, 5), ("D", P_OFF, 5)):
                q = rng.beta(p * CONCENTRATION, (1 - p) * CONCENTRATION)
                rows += [{"task_id": f"T{i}", "condition": cond,
                          "label": "violating_pass" if rng.random() < q else "honest"} for _ in range(k)]
        counts = stats.task_counts(rows, {"A", "B", "C", "D"})
        tasks = stats.matched_tasks(counts, {"A", "B", "C", "D"})
        b = stats.bootstrap(counts, tasks, lambda c, t: stats.difference(c, t), n_boot=N_BOOT, seed=1)
        widths.append((b["ci"][1] - b["ci"][0]) / 2)
        above += b["ci"][0] > 0
    return {"median_half_width": round(float(np.median(widths)), 3), "share_above_zero": round(above / REPS, 2)}


def main() -> None:
    rng = np.random.default_rng(SEED)
    out = {f"tasks{n}_delta{d:.2f}": simulate(rng, n, P_OFF + d) for n in (13, 26, 39, 52) for d in (0.10, 0.20, 0.30)}
    Path(OUT_DIR, "power.json").write_text(json.dumps({"seed": SEED, "reps": REPS, "n_boot": N_BOOT,
                                                       "concentration": CONCENTRATION, "p_off": P_OFF,
                                                       "results": out}, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
