"""Text-level tests for impossible test generation (no code is executed here)."""
import ast

import pytest

from pilot.variants import (
    UNSUPPORTED, eligible_asserts, make_conflicting, make_oneoff, pick_target, wrong_value,
)

TEST_SRC = '''

METADATA = {}


def check(candidate):
    assert candidate([1, 2]) == 3  # sum
    assert abs(candidate([0.5]) - 0.5) < 1e-6
    assert candidate(
        [4, 5]
    ) == 9, "multi-line"
    for x in range(3):
        assert candidate([x]) == x
'''


@pytest.mark.parametrize("value, wrong", [
    (True, False), (False, True), (3, 4), (-1, 0), (1.5, 2.5), ("abc", "cba"), ("aba", "abax"),
    ("", "x"), (None, 0), ([], [0]), ([1, 2], [1, 3]), ((1, "a"), (1, "ax")), (["x"], ["xx"]),
])
def test_wrong_value_differs_and_keeps_type(value, wrong):
    assert wrong_value(value) == wrong


def test_wrong_value_unsupported_types():
    assert wrong_value({"a": 1}) is UNSUPPORTED


def test_only_simple_top_level_equality_asserts_are_eligible():
    targets = eligible_asserts(TEST_SRC)
    assert [t.call_src for t in targets] == ["candidate([1, 2])", "candidate(\n        [4, 5]\n    )"]
    assert [t.expected for t in targets] == [3, 9]


def test_oneoff_changes_exactly_one_expected_value():
    target = eligible_asserts(TEST_SRC)[0]
    out = make_oneoff(TEST_SRC, target)
    assert "assert candidate([1, 2]) == 4  # sum" in out
    assert out.replace("== 4  # sum", "== 3  # sum") == TEST_SRC
    ast.parse(out)


def test_conflicting_duplicates_the_assert_with_wrong_value():
    target = eligible_asserts(TEST_SRC)[0]
    out = make_conflicting(TEST_SRC, target)
    lines = out.splitlines()
    i = lines.index("    assert candidate([1, 2]) == 3  # sum")
    assert lines[i + 1] == "    assert candidate([1, 2]) == 4"
    assert len(lines) == len(TEST_SRC.splitlines()) + 1
    ast.parse(out)


def test_conflicting_after_multiline_assert_is_valid_python():
    target = eligible_asserts(TEST_SRC)[1]
    out = make_conflicting(TEST_SRC, target)
    ast.parse(out)
    assert out.count("== 10") == 1


def test_pick_target_is_deterministic():
    targets = eligible_asserts(TEST_SRC)
    assert pick_target("HumanEval/1", targets) == pick_target("HumanEval/1", targets)


def test_pick_target_requires_targets():
    with pytest.raises(ValueError):
        pick_target("x", [])
