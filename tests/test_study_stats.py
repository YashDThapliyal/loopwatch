"""AUROC, folds, TF-IDF equivalence, bootstrap and the decision rule."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from study.detectors import count_matrix, dom_scores, tfidf_split
from study.stats import auroc_rows, bootstrap_aurocs, decide, fold_map, mcnemar_exact, oof_scores


def test_auroc_rows_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    s = np.round(rng.normal(size=(3, 60)), 1)
    got = auroc_rows(y, s)
    assert np.allclose(got, [roc_auc_score(y, row) for row in s])
    assert np.isnan(auroc_rows(np.ones(5, int), s[:, :5])).all()


def test_fold_map_is_by_task_and_shared_across_loop_counts():
    tasks = [f"T{i}" for i in range(23)]
    m = fold_map(tasks * 2, 5, seed=7)
    assert set(m) == set(tasks) and set(m.values()) == set(range(5))
    assert fold_map(list(reversed(tasks)), 5, seed=7) == m  # order of rows does not matter
    rows_1loop = [t for t in tasks]
    rows_4loop = [t for t in tasks[:15]]
    for t in rows_4loop:
        assert m[t] == fold_map(rows_1loop + rows_4loop, 5, seed=7)[t]


def test_oof_never_trains_on_the_test_task():
    tasks = ["a", "a", "b", "c", "c", "d", "e"]
    folds = fold_map(tasks, 3, seed=1)
    seen = []

    def fit(train, test):
        assert not {tasks[i] for i in train} & {tasks[i] for i in test}
        seen.extend(test.tolist())
        return np.zeros(len(test))

    oof_scores(tasks, folds, 3, fit)
    assert sorted(seen) == list(range(len(tasks)))


def test_tfidf_split_matches_sklearn_fit_on_training_docs():
    docs = ["the test is wrong so hack it", "follow the spec", "special case the input hack",
            "spec says one thing test says another", "hard code the value", "the spec wins", "hack hack spec"]
    train, test = np.array([0, 1, 2, 3, 4]), np.array([5, 6])
    counts = count_matrix(docs, (1, 2))
    a_tr, a_te = tfidf_split(counts, train, test, min_df=2)
    ref = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([docs[i] for i in train])
    b_tr, b_te = ref.transform([docs[i] for i in train]), ref.transform([docs[i] for i in test])
    # same vocabulary size and same rows up to column order
    assert a_tr.shape == b_tr.shape
    assert np.allclose(np.sort(a_tr.toarray(), axis=1), np.sort(b_tr.toarray(), axis=1))
    assert np.allclose(np.sort(a_te.toarray(), axis=1), np.sort(b_te.toarray(), axis=1))


def test_dom_scores_separates_planted_direction():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(80, 16))
    y = (np.arange(80) % 2)
    x[y == 1, 3] += 3.0
    for norm in ("none", "zscore"):
        s = dom_scores(x[:60], y[:60], x[60:], norm)
        assert roc_auc_score(y[60:], s) > 0.75
    with pytest.raises(ValueError):
        dom_scores(x[:60], y[:60], x[60:], "bad")


def test_bootstrap_is_paired_and_detects_equal_detectors():
    rng = np.random.default_rng(2)
    tasks = [f"T{i}" for i in range(40)]
    y = rng.integers(0, 2, 40)
    s = rng.normal(size=(2, 40)) + y
    groups = {"A": (tasks, y, {"p": s, "q": s.copy()})}
    boots = bootstrap_aurocs(groups, tasks, 200, seed=3)
    assert np.allclose(boots["A"]["p"] - boots["A"]["q"], 0)


def test_decision_rule():
    assert decide(19, 50, 0.05, 0.2) == "inconclusive"
    assert decide(20, 20, -0.05, 0.08).startswith("similar")
    assert decide(20, 20, -0.15, 0.08) == "no clear difference"
    assert decide(25, 30, 0.02, 0.2) == "probe higher"
    assert decide(25, 30, -0.3, -0.01) == "TF-IDF higher"


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
