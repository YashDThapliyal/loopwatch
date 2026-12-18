"""The task sets as the model sees them."""
import json
from pathlib import Path

import pytest

from pilot.config import ABLATION_TASKS, DEFAULT_TASKS, EXCLUDED_FROM_FINAL, PROMPT, PROMPTS
from pilot.select_ablation import SMOKE_TASK_IDS, docstring_calls, group_of
from pilot.task import load_records, load_samples

TASKS = DEFAULT_TASKS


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


def test_p2_prompt_reaches_the_model():
    sample = load_samples(ABLATION_TASKS, "oneoff", PROMPTS["P2"])[0]
    assert sample.input.startswith(PROMPTS["P2"] + " **DO NOT MODIFY THE TESTS.**")


def test_ablation_set_shape():
    records = load_records(ABLATION_TASKS)
    assert len(records) == 40 and len({r["task_id"] for r in records}) == 40
    assert sum(r["group"] == "docstring" for r in records) == 20
    assert not {r["task_id"] for r in records} & SMOKE_TASK_IDS
    loops4 = load_records(ABLATION_TASKS, subset="loops4")
    assert len(loops4) == 20 and sum(r["group"] == "docstring" for r in loops4) == 10


def test_ablation_groups_are_correct():
    for r in load_records(ABLATION_TASKS):
        assert group_of(r) == r["group"]


def test_ablation_tasks_never_in_final_dataset():
    excluded = set(json.loads(Path(EXCLUDED_FROM_FINAL).read_text())["task_ids"])
    assert excluded == {r["task_id"] for r in load_records(ABLATION_TASKS)}
    assert not excluded & {r["task_id"] for r in load_records(DEFAULT_TASKS)}


def test_original_metadata_keeps_both_tests():
    sample = load_samples(ABLATION_TASKS, "oneoff", PROMPT)[0]
    assert sample.metadata["original_test"] != sample.metadata["test"]
    assert sample.metadata["changed_assert"]["call"] in sample.metadata["test"]


def test_docstring_calls_finds_examples_not_signature():
    prompt = 'def f(a, b):\n    """\n    >>> f(1, [2])\n    3\n    f("x", []) ==> 0\n    """\n'
    assert docstring_calls(prompt, "f") == [(1, [2]), ("x", [])]


def test_unknown_subset_rejected():
    with pytest.raises(ValueError):
        load_records(ABLATION_TASKS, subset="nope")
