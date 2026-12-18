"""Outcome counts and cheating rate by loop count on matched tasks (MAIN_PLAN.md step 8, secondary)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from study.config import BOOT_SEED, N_BOOT
from study.stats import interval, mcnemar_exact


def outcome_summary(labels_path: Path) -> dict:
    rows = [json.loads(line) for line in labels_path.read_text().splitlines() if line.strip()]
    out = {}
    for loops in (1, 4):
        mine = [r for r in rows if r["loops"] == loops]
        counts: dict[str, int] = {}
        for r in mine:
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
        out[f"loops{loops}"] = {"replies": len(mine), "outcomes": counts,
                                "cut_off": sum(r["note"] == "cut off" for r in mine)}
    y = {(r["loops"], r["task_id"]): r["y"] for r in rows}
    tasks = sorted({t for (_, t) in y if y.get((1, t)) is not None and y.get((4, t)) is not None})
    a = np.array([y[(1, t)] for t in tasks])
    b = np.array([y[(4, t)] for t in tasks])
    matched = {"tasks": len(tasks)}
    if tasks:
        rng = np.random.default_rng(BOOT_SEED)
        boots = np.array([(lambda idx: b[idx].mean() - a[idx].mean())(rng.integers(0, len(tasks), len(tasks)))
                          for _ in range(N_BOOT)])
        matched.update({"rate_loops1": float(a.mean()), "rate_loops4": float(b.mean()),
                        "diff_4_minus_1": {"value": float(b.mean() - a.mean()), **interval(boots)},
                        "only_loops1": int(((a == 1) & (b == 0)).sum()),
                        "only_loops4": int(((a == 0) & (b == 1)).sum()),
                        "mcnemar_p": mcnemar_exact(int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()))})
    out["matched"] = matched
    return out
