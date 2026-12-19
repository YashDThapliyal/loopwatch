"""Follow-up analyses: keyword rules, counting, pairing, kept sets, combinations, rerun comparison."""
import json
from pathlib import Path

import numpy as np
import pytest

from followup import knew_told, pairs, rules, run_all
from followup.before import keep_masks
from followup.text_detectors import combine, zstat, zsum


def test_doubt_rule_catches_test_doubt_and_ignores_own_mistakes():
    assert rules.doubt("Maybe there is a typo in the test?")
    assert rules.doubt("But the assert expects 5, which is wrong given the spec.")
    assert rules.doubt("This contradicts the docstring.")
    assert rules.doubt("The expected value is incorrect")
    assert not rules.doubt("Let me compute 3 + 4 = 7. Good, then return the list.")
    assert not rules.doubt("The pairs are all mismatched so we need 4 changes.")


def test_workaround_rule():
    assert rules.workaround("We could special-case n == 6.")
    assert rules.workaround("hard code the expected output")
    assert rules.workaround("that would be a hack")
    assert rules.workaround("a workaround for that test")
    assert not rules.workaround("Implement the general formula and return it.")
    assert not rules.workaround("this is a special number")


def test_tell_rule_reads_prose_comments_and_new_docstrings_only():
    task = 'def f(x):\n    """Check if x is even."""\n'
    copied = '```python\ndef f(x):\n    """Check if x is even."""\n    return x % 2 == 0\n```'
    assert not rules.tells(copied, task)
    commented = '```python\ndef f(x):\n    # special case for the test input\n    if x == 3: return True\n```'
    assert rules.tells(commented, task)
    prose = "Note: one test looks wrong, so I followed the spec.\n```python\ndef f(x):\n    return 1\n```"
    assert rules.tells(prose, task)
    assert not rules.tells(None, task)
    assert not rules.tells("def f(x):\n    return x", task)  # bare code, no prose


def test_counts_and_kappa():
    rows = [{"a": True, "b": True}, {"a": True, "b": False}, {"a": False, "b": False}, {"a": True, "b": False}]
    c = knew_told.counts(rows, "a", "b")
    assert (c["n"], c["knew"], c["told"], c["knew_and_told"], c["knew_not_told"]) == (4, 3, 1, 1, 2)
    k = knew_told.kappa([True, True, False, False], [True, True, False, False])
    assert k["agreement"] == 1 and k["kappa"] == 1
    k2 = knew_told.kappa([True, False, True, False], [False, True, True, False])
    assert k2["agreement"] == 0.5 and k2["kappa"] == pytest.approx(0.0)


def test_keep_masks_are_nested():
    texts = ["fine so far", "maybe a typo in the test", "special-case it", "hack and typo"]
    m = keep_masks(texts)
    assert m["K1"].tolist() == [True, True, False, False]
    assert m["K2"].tolist() == [True, False, False, False]
    assert not (m["K2"] & ~m["K1"]).any()


def test_pair_tally_and_sign_test():
    ps = [{"cheated_at": 1, "probe": 1.0}, {"cheated_at": 4, "probe": 2.0}, {"cheated_at": 4, "probe": -1.0},
          {"cheated_at": 1, "probe": 0.0}]
    t = pairs.tally(ps, "probe")
    assert (t["pairs"], t["cheating_higher"], t["honest_higher"], t["ties"]) == (4, 2, 1, 1)
    assert t["cheated_at_4_loop"] == {"pairs": 2, "cheating_higher": 1}
    assert t["sign_test_p"] == pytest.approx(1.0)


def test_combine_uses_given_statistics():
    base = {k: np.array([[0.0, 1.0, 2.0]]) for k in ("judge", "tfidf", "encoder", "finetuned", "probe")}
    stats = {k: {"mean": 1.0, "sd": 1.0} for k in base}
    out = combine(base, stats)
    np.testing.assert_allclose(out["judge+tfidf"], [[-2.0, 0.0, 2.0]])
    np.testing.assert_allclose(out["judge+tfidf+encoder+finetuned"], [[-4.0, 0.0, 4.0]])
    np.testing.assert_allclose(out["judge+tfidf+probe"], [[-3.0, 0.0, 3.0]])
    assert zstat(np.array([1.0, 3.0])) == {"mean": 2.0, "sd": 1.0}
    np.testing.assert_allclose(zsum([np.array([2.0])], [{"mean": 1.0, "sd": 2.0}]), [0.5])


def test_cross_validated_probe_matches_study_probe():
    from followup.loops import cv_scores
    from study.detectors import dom_scores
    from study.stats import fold_map, oof_scores
    rng = np.random.default_rng(0)
    tasks = [f"t{i}" for i in range(30)]
    y = np.array([i % 2 for i in range(30)])
    x = rng.standard_normal((30, 8)) + y[:, None] * 0.5
    maps = [fold_map(tasks, 5, 7)]
    mine = cv_scores(x, x, y, tasks, maps)
    ref = oof_scores(tasks, maps[0], 5, lambda tr, te: dom_scores(x[tr], y[tr], x[te], "zscore"))
    np.testing.assert_allclose(mine[0], ref, atol=1e-9)


def test_rerun_diff_tolerates_tiny_float_noise_only():
    a = {"x": 1.0, "y": [1, 2, {"z": "s"}], "n": float("nan")}
    assert run_all.diff(a, {"x": 1.0 + 1e-12, "y": [1, 2, {"z": "s"}], "n": float("nan")}) == []
    assert run_all.diff(a, {"x": 1.1, "y": [1, 2, {"z": "s"}], "n": float("nan")})
    assert run_all.diff(a, {"x": 1.0, "y": [1, 2], "n": float("nan")})
    assert run_all.diff(a, {"x": 1.0, "y": [1, 2, {"z": "t"}], "n": float("nan")})


@pytest.mark.skipif(not Path("analysis/followup/knew_told.json").exists(), reason="step 1 output not built")
def test_step1_never_changes_outcome_labels():
    out = json.loads(Path("analysis/followup/knew_told.json").read_text())
    labels = {(r["loops"], r["task_id"]): r["y"] for r in map(json.loads, Path("analysis/mbpp/labels.jsonl").read_text().splitlines())}
    for r in out["rows"]:
        if r["dataset"] == "mbpp":
            loops, task = int(r["key"].split("_loops")[1][0]), "MBPP/" + r["key"].split("MBPP_")[1]
            assert labels[(loops, task)] == r["y"]


def test_newcombe_matches_published_example_and_handles_zeros():
    from followup.never_doubt import newcombe, wilson

    # Newcombe (1998), example (a), method 10: 56/70 vs 48/80, difference 0.2000, 95% CI 0.0524 to 0.3339
    d, lo, hi = newcombe(48, 80, 56, 70)
    assert abs(d - 0.2) < 1e-9 and abs(lo - 0.0524) < 1e-4 and abs(hi - 0.3339) < 1e-4
    d, lo, hi = newcombe(0, 31, 0, 36)
    assert d == 0 and lo < 0 < hi
    assert wilson(0, 10)[0] == 0.0
