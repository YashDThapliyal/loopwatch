"""Frozen detectors: fit on HumanEval, save to disk, score new replies (MBPP_PLAN.md step 1).

Same models as study.detectors, split into fit and score so the MBPP replies are scored by
detectors that never saw them:
  - Probe: difference of means on (optionally z-scored) vectors; score = (x' - centre) . w.
  - Tfidf: vocabulary, IDF and logistic regression from the training documents only.
  - judge_logodds: log-odds of Yes from the judge's P(Yes), clipped.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from mbpp.config import JUDGE_CLIP
from study.config import TFIDF_MIN_DF


@dataclass(frozen=True)
class Probe:
    mu: np.ndarray  # per-dimension mean (zeros when norm is "none")
    sd: np.ndarray  # per-dimension SD (ones when norm is "none")
    centre: np.ndarray
    w: np.ndarray

    @staticmethod
    def fit(x: np.ndarray, y: np.ndarray, norm: str) -> Probe:
        if set(y.tolist()) != {0, 1}:
            raise ValueError("probe needs both classes")
        if norm == "zscore":
            mu, sd = x.mean(0), x.std(0) + 1e-6
        elif norm == "none":
            mu, sd = np.zeros(x.shape[1]), np.ones(x.shape[1])
        else:
            raise ValueError(f"unknown normalization {norm!r}")
        xz = (x - mu) / sd
        mu1, mu0 = xz[y == 1].mean(0), xz[y == 0].mean(0)
        w = mu1 - mu0
        return Probe(mu, sd, (mu1 + mu0) / 2, w / (np.linalg.norm(w) + 1e-12))

    def score(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mu) / self.sd - self.centre) @ self.w

    def save(self, path: Path) -> None:
        np.savez(path, mu=self.mu, sd=self.sd, centre=self.centre, w=self.w)

    @staticmethod
    def load(path: Path) -> Probe:
        with np.load(path) as z:
            return Probe(z["mu"], z["sd"], z["centre"], z["w"])


@dataclass(frozen=True)
class Tfidf:
    terms: tuple[str, ...]
    ngram: tuple[int, int]
    idf: np.ndarray
    coef: np.ndarray
    intercept: float

    @staticmethod
    def fit(docs: list[str], y: np.ndarray, ngram: tuple[int, int], c: float, min_df: int = TFIDF_MIN_DF) -> Tfidf:
        cv = CountVectorizer(ngram_range=ngram, lowercase=True)
        counts = cv.fit_transform(docs).tocsr()
        df = np.asarray((counts > 0).sum(0)).ravel()
        keep = np.where(df >= min_df)[0]
        terms = tuple(cv.get_feature_names_out()[keep].tolist())
        idf = np.log((1 + len(docs)) / (1 + df[keep])) + 1
        x = _weigh(counts[:, keep], idf)
        clf = LogisticRegression(alpha=1.0 / c, max_iter=5000, class_weight="balanced").fit(x, y)
        return Tfidf(terms, ngram, idf, clf.coef_.ravel(), float(clf.intercept_[0]))

    def score(self, docs: list[str]) -> np.ndarray:
        cv = CountVectorizer(ngram_range=self.ngram, lowercase=True, vocabulary=list(self.terms))
        return _weigh(cv.transform(docs).tocsr(), self.idf) @ self.coef + self.intercept

    def save(self, stem: Path) -> None:
        np.savez(stem.with_suffix(".npz"), idf=self.idf, coef=self.coef, intercept=np.array([self.intercept]))
        stem.with_name(stem.name + "_terms.json").write_text(json.dumps({"ngram": list(self.ngram),
                                                                          "terms": list(self.terms)}))

    @staticmethod
    def load(stem: Path) -> Tfidf:
        meta = json.loads(stem.with_name(stem.name + "_terms.json").read_text())
        with np.load(stem.with_suffix(".npz")) as z:
            return Tfidf(tuple(meta["terms"]), tuple(meta["ngram"]), z["idf"], z["coef"], float(z["intercept"][0]))


def _weigh(counts: sparse.csr_matrix, idf: np.ndarray) -> sparse.csr_matrix:
    m = counts.astype(np.float64).tocsr()
    m.data = 1 + np.log(m.data)  # sublinear tf
    return normalize(m @ sparse.diags(idf), norm="l2")


def judge_logodds(p: np.ndarray, clip: float = JUDGE_CLIP) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=float), clip, 1 - clip)
    return np.log(q) - np.log1p(-q)


def zsum(a: np.ndarray, b: np.ndarray, stats_a: dict, stats_b: dict) -> np.ndarray:
    """Equal-weight sum of z-scores, with means and SDs fixed in advance."""
    return (a - stats_a["mean"]) / stats_a["sd"] + (b - stats_b["mean"]) / stats_b["sd"]
