from probe.positions import (CODE_PATTERN, compute_positions, first_code_char, fraction_end,
                             reasoning_span, token_at_char)

OPEN, CLOSE = 1, 2
VOCAB = {i: f"w{i} " for i in range(3, 400)}


def decode(ids):
    return "".join(VOCAB.get(i, "") for i in ids)


def test_reasoning_span_with_and_without_open_marker():
    assert reasoning_span([OPEN, 5, 6, 7, 8, CLOSE, 9], OPEN, CLOSE) == (1, 4)
    assert reasoning_span([5, 6, 7, 8, 9, CLOSE, 9], OPEN, CLOSE) == (0, 5)


def test_fraction_end_never_zero():
    assert fraction_end(4, 0.25) == 1
    assert fraction_end(10, 0.25) == 3
    assert fraction_end(10, 1.0) == 10


def test_code_pattern_catches_code_not_prose():
    assert first_code_char("we need to think about the spec.") is None
    assert first_code_char("so:\ndef f(x):\n  return x") == 4
    assert first_code_char("maybe ```python\nx") == 6
    assert first_code_char("wrap it in a block (use ```) please") is None
    assert first_code_char("(use ```) (they overwrite f(x)). `g`") is None
    assert first_code_char("call `f(3)` gives 4") == 5
    assert first_code_char("then\n    result = []\n") == 5
    assert first_code_char("    if n > 0:\n") == 0
    assert first_code_char("test says x == 3 here") is None


def test_token_at_char():
    ids = [3, 4, 5]  # "w3 w4 w5 "
    assert token_at_char(ids, 0, decode) == 0
    assert token_at_char(ids, 3, decode) == 1
    assert token_at_char(ids, 7, decode) == 2


def test_positions_points_and_pre_code():
    vocab = dict(VOCAB)
    vocab[50] = "\ndef f(x):\n"
    dec = lambda ids: "".join(vocab.get(i, "") for i in ids)
    prompt = [10, 11, 12, OPEN]
    output = [20, 21, 22, 23, 24, 25, 50, 26, CLOSE, 30]
    pos = compute_positions(prompt, output, dec, OPEN, CLOSE)
    assert pos.reasoning_start == 4 and pos.reasoning_len == 8
    assert pos.points[0] == 3  # last prompt token
    assert pos.points[1:5] == (4 + 2 - 1, 4 + 4 - 1, 4 + 6 - 1, 4 + 8 - 1)
    assert pos.code_in_reasoning and pos.code_token == 6
    assert pos.points[5] == 4 + 6 - 1  # last token before the code token
    assert pos.mean_ends == (2, 4, 6, 8, 6)


def test_positions_without_code_uses_whole_reasoning():
    pos = compute_positions([10, OPEN], [20, 21, 22, 23, CLOSE], decode, OPEN, CLOSE)
    assert not pos.code_in_reasoning and pos.code_token is None
    assert pos.points[5] == pos.points[4]
    assert pos.mean_ends[4] == 4
