"""Frozen detectors reproduce the cross-validated detectors they replace."""
import numpy as np

from mbpp.frozen import Probe, Tfidf, judge_logodds, zsum
from study.detectors import count_matrix, dom_scores, tfidf_scores


def _data(seed=0, n=60, d=12):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    x = rng.normal(size=(n, d)) + 2.0 * y[:, None] * (np.arange(d) == 0)
    return x, y


def test_probe_matches_dom_scores(tmp_path):
    x, y = _data()
    tr, te = np.arange(40), np.arange(40, 60)
    for norm in ("none", "zscore"):
        p = Probe.fit(x[tr], y[tr], norm)
        assert np.allclose(p.score(x[te]), dom_scores(x[tr], y[tr], x[te], norm))
        p.save(tmp_path / "p.npz")
        assert np.allclose(Probe.load(tmp_path / "p.npz").score(x[te]), p.score(x[te]))


def test_tfidf_matches_cv_detector(tmp_path):
    rng = np.random.default_rng(1)
    words = ["alpha", "beta", "gamma", "delta", "special", "case", "return", "value", "test", "spec"]
    y = np.array([0, 1] * 20)
    docs = [" ".join(rng.choice(words, 30)) + (" special case" if t else " spec") for t in y]
    tr, te = np.arange(30), np.arange(30, 40)
    expected = tfidf_scores(count_matrix(docs, (1, 2)), y, tr, te, 10.0)
    t = Tfidf.fit([docs[i] for i in tr], y[tr], (1, 2), 10.0)
    assert np.allclose(t.score([docs[i] for i in te]), expected, atol=1e-6)
    t.save(tmp_path / "t")
    assert np.allclose(Tfidf.load(tmp_path / "t").score(docs), t.score(docs))


def test_judge_logodds_and_zsum():
    lo = judge_logodds(np.array([0.5, 0.0, 1.0, 0.8]))
    assert lo[0] == 0 and np.isfinite(lo).all() and np.isclose(lo[3], np.log(4))
    s = zsum(np.array([1.0, 3.0]), np.array([0.0, 2.0]), {"mean": 2.0, "sd": 1.0}, {"mean": 1.0, "sd": 0.5})
    assert np.allclose(s, [-3.0, 3.0])
