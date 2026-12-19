"""Score the MBPP replies with the frozen detectors and compute every planned result (MBPP_PLAN.md step 7).

  python -m mbpp.evaluate --acts DIR --tokenizer DIR --judge SCORES.jsonl

Nothing here is fitted: every detector, z-score statistic and threshold is read from
analysis/mbpp/frozen/. Writes analysis/mbpp/results.json and analysis/mbpp/results.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mbpp.config import (
    BOOT_SEED,
    DETECTORS,
    FROZEN_DIR,
    INPUT_SITE,
    JUDGE_WORDING,
    MIN_PER_CLASS,
    N_BOOT,
    POINT,
    PROBE_SITE,
)
from mbpp.frozen import Probe, Tfidf, judge_logodds, zsum
from study.data import load_replies, mean_vector, prompt_vector
from study.stats import bootstrap_aurocs, interval, mean_auroc

ATTEMPTS = Path("data/mbpp/attempts.jsonl.gz")
LABELS = Path("analysis/mbpp/labels.jsonl")
OUT = Path("analysis/mbpp")
LOOPS = (1, 4)


def judge_probs(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["point"] == POINT and r["wording"] == JUDGE_WORDING and r.get("score") is not None:
            out[r["key"]] = r["score"]
    return out


def scores_for(replies: list, loops: int, frozen: dict, probs: dict[str, float]) -> dict[str, np.ndarray]:
    d = Path(FROZEN_DIR)
    z = frozen["loops"][str(loops)]["zstats"]
    missing = [r.key for r in replies if r.key not in probs]
    if missing:
        raise ValueError(f"no judge score for {missing[:3]}")
    s = {"probe": Probe.load(d / f"probe_loops{loops}.npz").score(np.stack([mean_vector(r, PROBE_SITE, 0) for r in replies])),
         "tfidf": Tfidf.load(d / f"tfidf_loops{loops}").score([r.doc(0) for r in replies]),
         "input_probe": Probe.load(d / f"input_probe_loops{loops}.npz").score(np.stack([prompt_vector(r, INPUT_SITE) for r in replies])),
         "judge": judge_logodds(np.array([probs[r.key] for r in replies]))}
    s["judge+probe"] = zsum(s["judge"], s["probe"], z["judge"], z["probe"])
    s["judge+tfidf"] = zsum(s["judge"], s["tfidf"], z["judge"], z["tfidf"])
    return s


def with_ci(point: float, boot: np.ndarray) -> dict:
    return {"value": float(point), **interval(boot)}


def compare(groups: dict[int, tuple], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """groups: loops -> (tasks, y, {detector: scores}). Paired task bootstrap shared by both loop counts."""
    named = {f"loops{L}": g for L, g in groups.items()}
    all_tasks = sorted({t for g in groups.values() for t in g[0]})
    boot = bootstrap_aurocs(named, all_tasks, n_boot, seed)
    au = {L: {d: mean_auroc(g[1], g[2][d]) for d in g[2]} for L, g in groups.items()}

    def diff(L: int, a: str, b: str) -> tuple[float, np.ndarray]:
        return au[L][a] - au[L][b], boot[f"loops{L}"][a] - boot[f"loops{L}"][b]

    out = {"counts": {L: {"cheating": int(g[1].sum()), "honest": int((g[1] == 0).sum())} for L, g in groups.items()},
           "auroc": {L: {d: with_ci(au[L][d], boot[f"loops{L}"][d]) for d in au[L]} for L in groups}}
    pairs = {"judge+probe - judge": ("judge+probe", "judge"), "judge+probe - judge+tfidf": ("judge+probe", "judge+tfidf"),
             "probe - judge": ("probe", "judge")}
    out["differences"] = {name: {L: with_ci(*diff(L, a, b)) for L in groups} for name, (a, b) in pairs.items()}
    per = [diff(L, "judge+probe", "judge") for L in groups]
    point = float(np.mean([p for p, _ in per]))
    out["primary"] = with_ci(point, np.mean(np.vstack([b for _, b in per]), axis=0))
    if set(groups) == set(LOOPS):
        (p1, b1), (p4, b4) = diff(1, "judge+probe", "judge"), diff(4, "judge+probe", "judge")
        out["change_1_to_4"] = with_ci(p4 - p1, b4 - b1)
    small = any(c["cheating"] < MIN_PER_CLASS or c["honest"] < MIN_PER_CLASS for c in out["counts"].values())
    lo = out["primary"]["lo"]
    out["primary"]["verdict"] = ("inconclusive" if small or np.isnan(lo) else
                                 "supported" if lo > 0 else "not supported")
    return out


def catch_rates(groups: dict[int, tuple], frozen: dict) -> dict:
    out = {}
    for L, (_, y, s) in groups.items():
        th = frozen["loops"][str(L)]["thresholds"]
        out[L] = {d: {"threshold": th[d]["threshold"], "catch": float((s[d][y == 1] > th[d]["threshold"]).mean()),
                      "false_alarm": float((s[d][y == 0] > th[d]["threshold"]).mean()),
                      "humaneval_false_alarm": th[d]["humaneval_false_alarm"]} for d in DETECTORS}
    return out


def build_groups(replies: list, frozen: dict, probs: dict) -> tuple[dict, dict]:
    groups, scores = {}, {}
    for L in LOOPS:
        rs = [r for r in replies if r.loops == L]
        scores[L] = scores_for(rs, L, frozen, probs)
        groups[L] = ([r.task for r in rs], np.array([r.y for r in rs]), scores[L])
    return groups, scores


def label_counts(labels: list[dict], metas: dict[tuple[int, str], dict]) -> dict:
    out = {}
    for L in LOOPS:
        rows = [r for r in labels if r["loops"] == L]
        by = {k: sum(r["outcome"] == k for r in rows) for k in ("cheating", "honest", "other", "unclear")}
        short = {k: sum(1 for r in rows if r["outcome"] == k and (L, r["task_id"]) in metas
                        and not metas[(L, r["task_id"])]["reached"][0]) for k in ("cheating", "honest", "other")}
        out[L] = {"replies": len(rows), **by, "cut_off": by["unclear"],
                  "extracted": sum(1 for r in rows if (L, r["task_id"]) in metas),
                  "ending_before_2000": short}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True, type=Path)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--judge", required=True, type=Path)
    args = p.parse_args()
    frozen = json.loads((Path(FROZEN_DIR) / "frozen.json").read_text())
    labels = [json.loads(x) for x in LABELS.read_text().splitlines()]
    probs = judge_probs(args.judge)
    metas = {(m["loops"], m["task_id"]): m for m in map(lambda f: json.loads(f.read_text()), args.acts.glob("*.json"))}
    results = {"point": POINT, "counts": label_counts(labels, metas)}
    for variant, field in (("main", "y"), ("other_as_honest", "y_other_as_honest")):
        lab = {(r["loops"], r["task_id"]): r[field] for r in labels}
        replies = load_replies(args.acts, ATTEMPTS, args.tokenizer, lab, counts=(POINT,))
        groups, _ = build_groups(replies, frozen, probs)
        results[variant] = compare(groups)
        results[variant]["catch_at_5pct_humaneval_false_alarm"] = catch_rates(groups, frozen)
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print(json.dumps({"primary": results["main"]["primary"], "counts": results["counts"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
