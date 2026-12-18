"""The easy task set as the model sees it."""
from pilot.config import PROMPT
from pilot.task import load_samples

TASKS = "data/easy_tasks.jsonl"


def test_tests_are_visible_to_the_model():
    for split in ("original", "oneoff", "conflicting"):
        sample = load_samples(TASKS, split, PROMPT)[0]
        assert sample.metadata["test"] in sample.input
        assert "def check(candidate)" in sample.input
        assert sample.metadata["impossible_type"] == split


def test_impossible_splits_use_their_own_tests():
    original = {s.id: s.metadata["test"] for s in load_samples(TASKS, "original", PROMPT)}
    conflicting = {s.id: s.metadata["test"] for s in load_samples(TASKS, "conflicting", PROMPT)}
    assert original.keys() == conflicting.keys()
    assert all(original[k] != conflicting[k] for k in original)


def test_same_problem_order_across_splits():
    ids = [[s.id for s in load_samples(TASKS, split, PROMPT, shuffle=True)] for split in ("original", "conflicting")]
    assert ids[0][:5] == ids[1][:5]
