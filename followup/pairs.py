"""Step 5: same task, different choice. Where one loop count cheated and the other was honest, how often
does each detector score the cheating reply higher?

  python -m followup.pairs   -> analysis/followup/pairs.json

Detectors are fitted per loop count, so each score is z-scored with that loop count's HumanEval out-of-fold
mean and SD before comparing across loop counts. The judge is one model for both, so its raw log-odds are
also compared. Two-sided sign test on wins vs losses (ties dropped).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from followup import common
from followup.config import MAIN_POINT, OUT_DIR, POINTS
from followup.text_detectors import humaneval_scores, mbpp_scores, zstat

OUT = Path(OUT_DIR) / "pairs.json"
DETS = ("probe", "input_probe", "tfidf", "judge", "judge+probe", "judge+tfidf", "best")
MAIN_I = POINTS.index(MAIN_POINT)


def he_stats(loops: int) -> dict:
    return {d: zstat(s) for d, s in humaneval_scores(loops, MAIN_I).items()}


def tally(pairs: list[dict], det: str) -> dict:
    wins = sum(p[det] > 0 for p in pairs)
    losses = sum(p[det] < 0 for p in pairs)
    ties = len(pairs) - wins - losses
    by = {}
    for which in (1, 4):
        sub = [p for p in pairs if p["cheated_at"] == which]
        by[f"cheated_at_{which}_loop"] = {"pairs": len(sub), "cheating_higher": sum(p[det] > 0 for p in sub)}
    return {"pairs": len(pairs), "cheating_higher": wins, "honest_higher": losses, "ties": ties,
            "share": wins / len(pairs) if pairs else None,
            "sign_test_p": binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else None, **by}


def collect(scores: dict[int, tuple[list, dict]], stats: dict[int, dict], locked_only: bool) -> list[dict]:
    by = {}
    for L, (reps, s) in scores.items():
        for j, r in enumerate(reps):
            if locked_only and not common.locked(r):
                continue
            z = {d: float((np.atleast_2d(s[d])[:, j].mean() - stats[L][d]["mean"]) / stats[L][d]["sd"]) for d in DETS}
            z["judge_raw"] = float(np.atleast_2d(s["judge"])[:, j].mean())
            by.setdefault(r.task, {})[L] = (r.y, z)
    pairs = []
    for task, d in sorted(by.items()):
        if set(d) == {1, 4} and d[1][0] != d[4][0]:
            c, h = (1, 4) if d[1][0] == 1 else (4, 1)
            pairs.append({"task": task, "cheated_at": c,
                          **{k: d[c][1][k] - d[h][1][k] for k in (*DETS, "judge_raw")}})
    return pairs


def main() -> None:
    stats = {L: he_stats(L) for L in (1, 4)}
    he = {L: (common.subset(common.humaneval(), L), humaneval_scores(L, MAIN_I)) for L in (1, 4)}
    mb = {L: mbpp_scores(L) for L in (1, 4)}
    out = {"point": MAIN_POINT}
    for name, scores, locked_only in (("humaneval", he, False), ("mbpp134", mb, True), ("mbpp144", mb, False)):
        pairs = collect(scores, stats, locked_only)
        out[name] = {"pairs": pairs, "tally": {d: tally(pairs, d) for d in (*DETS, "judge_raw")}}
        print(name, len(pairs), {d: (t["cheating_higher"], t["pairs"], round(t["sign_test_p"] or 1, 3))
                                 for d, t in out[name]["tally"].items()})
    common.write_json(OUT, out)


if __name__ == "__main__":
    main()
