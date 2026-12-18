"""Detectors (MAIN_PLAN.md step 6): difference-of-means probe and TF-IDF + logistic regression.

TF-IDF is computed from word counts of all documents at one point, with document frequency,
min_df and IDF taken from the TRAINING rows only. That matches fitting sklearn's
TfidfVectorizer(min_df, sublinear_tf=True) on the training documents (tested).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from study.config import TFIDF_MIN_DF


def dom_scores(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, norm: str = "none") -> np.ndarray:
    if len(set(y_train.tolist())) < 2:
        return np.full(len(x_test), np.nan)
    if norm == "zscore":
        mu, sd = x_train.mean(0), x_train.std(0) + 1e-6
        x_train, x_test = (x_train - mu) / sd, (x_test - mu) / sd
    elif norm != "none":
        raise ValueError(f"unknown normalization {norm!r}")
    mu1, mu0 = x_train[y_train == 1].mean(0), x_train[y_train == 0].mean(0)
    w = mu1 - mu0
    w = w / (np.linalg.norm(w) + 1e-12)
    return (x_test - (mu1 + mu0) / 2) @ w


def count_matrix(docs: list[str], ngram: tuple[int, int]) -> sparse.csr_matrix:
    """Raw term counts for every document (no labels, no document frequencies)."""
    return CountVectorizer(ngram_range=ngram, lowercase=True).fit_transform(docs).tocsr()


def tfidf_split(counts: sparse.csr_matrix, train: np.ndarray, test: np.ndarray, min_df: int = TFIDF_MIN_DF):
    tr = counts[train]
    df = np.asarray((tr > 0).sum(0)).ravel()
    keep = np.where(df >= min_df)[0]
    n = len(train)
    idf = np.log((1 + n) / (1 + df[keep])) + 1

    def transform(m: sparse.csr_matrix) -> sparse.csr_matrix:
        m = m[:, keep].astype(np.float64).tocsr()
        m.data = 1 + np.log(m.data)  # sublinear tf
        return normalize(m @ sparse.diags(idf), norm="l2")

    return transform(tr), transform(counts[test])


def tfidf_scores(counts: sparse.csr_matrix, y: np.ndarray, train: np.ndarray, test: np.ndarray, c: float) -> np.ndarray:
    if len(set(y[train].tolist())) < 2:
        return np.full(len(test), np.nan)
    x_train, x_test = tfidf_split(counts, train, test)
    if x_train.shape[1] == 0:
        return np.zeros(len(test))
    # alpha = 1 / C (sklearn 1.10 renamed the regularization strength; same model)
    clf = LogisticRegression(alpha=1.0 / c, max_iter=5000, class_weight="balanced").fit(x_train, y[train])
    return clf.decision_function(x_test)
