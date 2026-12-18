"""AUROC, task-grouped folds, paired task bootstrap and the decision rule (MAIN_PLAN.md step 8)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binomtest, rankdata

from study.config import MIN_PER_CLASS, SIMILAR_MARGIN


def auroc_rows(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """AUROC of each row of scores (seeds x replies) against y; ties count half. NaN without both classes."""
    scores = np.atleast_2d(scores)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(scores.shape[0], np.nan)
    ranks = rankdata(scores, axis=1)
    return (ranks[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def mean_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(np.nanmean(auroc_rows(y, scores)))


def fold_map(tasks: list[str], n_folds: int, seed: int) -> dict[str, int]:
    """Random task -> fold assignment. Built over ALL tasks, so a task has the same fold at both loop counts."""
    unique = sorted(set(tasks))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    return {t: i % n_folds for i, t in enumerate(unique)}


def oof_scores(tasks: list[str], folds: dict[str, int], n_folds: int, fit_score) -> np.ndarray:
    """Out-of-fold scores: fit_score(train_idx, test_idx) -> scores for test_idx."""
    fold_ids = np.array([folds[t] for t in tasks])
    out = np.full(len(tasks), np.nan)
    for f in range(n_folds):
        test = np.where(fold_ids == f)[0]
        train = np.where(fold_ids != f)[0]
        if len(test):
            out[test] = fit_score(train, test)
    return out


def task_rows(tasks: list[str]) -> dict[str, np.ndarray]:
    rows: dict[str, list[int]] = {}
    for i, t in enumerate(tasks):
        rows.setdefault(t, []).append(i)
    return {t: np.array(v) for t, v in rows.items()}


def bootstrap_aurocs(groups: dict, all_tasks: list[str], n_boot: int, seed: int) -> dict:
    """Resample tasks with replacement (shared across groups, so differences are paired).

    groups: name -> (tasks, y, {detector: scores (seeds x n)}). Returns name -> detector -> (n_boot,)
    seed-averaged AUROC on each resample.
    """
    rng = np.random.default_rng(seed)
    unique = sorted(set(all_tasks))
    rows = {name: task_rows(list(g[0])) for name, g in groups.items()}
    out = {name: {d: np.full(n_boot, np.nan) for d in g[2]} for name, g in groups.items()}
    for b in range(n_boot):
        drawn = rng.choice(len(unique), size=len(unique), replace=True)
        for name, (tasks, y, dets) in groups.items():
            idx = [rows[name][unique[j]] for j in drawn if unique[j] in rows[name]]
            if not idx:
                continue
            idx = np.concatenate(idx)
            for d, s in dets.items():
                out[name][d][b] = np.nanmean(auroc_rows(y[idx], np.atleast_2d(s)[:, idx]))
    return out


def interval(values: np.ndarray) -> dict:
    v = values[~np.isnan(values)]
    if len(v) == 0:
        return {"lo": float("nan"), "hi": float("nan"), "n_valid": 0}
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n_valid": int(len(v))}


def decide(n_cheat: int, n_honest: int, lo: float, hi: float) -> str:
    """MAIN_PLAN.md step 8 wording for probe minus TF-IDF."""
    if n_cheat < MIN_PER_CLASS or n_honest < MIN_PER_CLASS:
        return "inconclusive"
    if math.isnan(lo) or math.isnan(hi):
        return "inconclusive"
    if lo <= 0 <= hi:
        if -SIMILAR_MARGIN <= lo and hi <= SIMILAR_MARGIN:
            return "similar (no clear difference; whole interval within 0.10 of 0)"
        return "no clear difference"
    return "probe higher" if lo > 0 else "TF-IDF higher"


def mcnemar_exact(only_first: int, only_second: int) -> float:
    n = only_first + only_second
    return 1.0 if n == 0 else float(binomtest(only_first, n, 0.5).pvalue)
