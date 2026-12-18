"""Points at fixed numbers of reasoning tokens (MAIN_PLAN.md step 5)."""
import pytest

from probe.positions import compute_token_positions

OPEN, CLOSE = 12, 13


def test_points_capped_at_the_end_of_reasoning():
    prompt = list(range(100, 110))  # 10 prompt tokens
    output = [50] * 1500 + [CLOSE] + [60] * 30
    pos = compute_token_positions(prompt, output, OPEN, CLOSE, (500, 1000, 2000))
    assert pos.reasoning_start == 10 and pos.reasoning_len == 1500
    assert pos.points == (9, 10 + 499, 10 + 999, 10 + 1499)
    assert pos.mean_ends == (500, 1000, 1500)
    assert pos.reached == (True, True, False)
    assert pos.forward_len == 10 + 1500
    assert pos.point_names == ("prompt_last", "t500", "t1000", "t2000") and pos.mean_names == ("m500", "m1000", "m2000")


def test_end_marker_not_code_like_text_sets_the_end():
    output = [OPEN] + [7] * 20 + [CLOSE] + [8] * 5
    pos = compute_token_positions([1, 2, 3], output, OPEN, CLOSE, (10, 50))
    assert pos.reasoning_start == 4 and pos.reasoning_len == 20
    assert pos.points[-1] == 4 + 20 - 1 and pos.reached == (True, False)


def test_long_reasoning_is_truncated_at_the_last_point():
    output = [5] * 9000 + [CLOSE]
    pos = compute_token_positions([1], output, OPEN, CLOSE, (500, 8000))
    assert pos.forward_len == 1 + 8000 and pos.reached == (True, True)


def test_errors():
    with pytest.raises(ValueError):
        compute_token_positions([1], [5] * 10, OPEN, CLOSE, (5,))  # no end marker (cut off)
    with pytest.raises(ValueError):
        compute_token_positions([1], [5] * 10 + [CLOSE], OPEN, CLOSE, (8, 4))
