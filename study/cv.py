"""Out-of-fold scores over N_SEEDS task-grouped fold assignments (MAIN_PLAN.md step 6)."""
from __future__ import annotations

import numpy as np

from study.config import FOLD_SEED_BASE, N_FOLDS, N_SEEDS
from study.data import Reply, mean_vector, prompt_vector
from study.detectors import count_matrix, dom_scores, tfidf_scores
from study.stats import fold_map, oof_scores


def fold_maps(all_tasks: list[str], n_seeds: int = N_SEEDS) -> list[dict[str, int]]:
    """One task->fold map per seed, over every task, shared by all detectors and loop counts."""
    return [fold_map(all_tasks, N_FOLDS, FOLD_SEED_BASE + s) for s in range(n_seeds)]


def seeded(replies: list[Reply], maps: list[dict], fit_score) -> np.ndarray:
    tasks = [r.task for r in replies]
    return np.vstack([oof_scores(tasks, m, N_FOLDS, fit_score) for m in maps])


def probe_scores(replies: list[Reply], maps: list[dict], site: str, norm: str, i: int | None,
                 y: np.ndarray | None = None) -> np.ndarray:
    """Probe on the average so far at point i, or on the last prompt token when i is None."""
    x = np.stack([prompt_vector(r, site) if i is None else mean_vector(r, site, i) for r in replies])
    y = np.array([r.y for r in replies]) if y is None else y
    return seeded(replies, maps, lambda tr, te: dom_scores(x[tr], y[tr], x[te], norm))


def text_scores(replies: list[Reply], maps: list[dict], i: int, ngram: tuple[int, int], c: float,
                y: np.ndarray | None = None) -> np.ndarray:
    counts = count_matrix([r.doc(i) for r in replies], ngram)
    y = np.array([r.y for r in replies]) if y is None else y
    return seeded(replies, maps, lambda tr, te: tfidf_scores(counts, y, tr, te, c))
