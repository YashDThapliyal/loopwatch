"""Splitting a test into separately runnable units (text level, nothing executed)."""
import ast

import pytest

from pilot.units import single_unit_test, split_units, unit_index_at_line, unit_program, unit_programs

TEST = '''
METADATA = {}


def check(candidate):
    x = 2
    assert candidate(1) == 1
    assert candidate(
        x
    ) == 4, "multi"
    for i in range(3):
        assert candidate(i) == i * i
    assert True
'''


def test_units_are_top_level_statements_with_asserts():
    units = split_units(TEST)
    assert [(u.lineno, u.end_lineno) for u in units] == [(7, 7), (8, 10), (11, 12), (13, 13)]


def test_unit_index_at_line():
    assert unit_index_at_line(TEST, 9) == 1
    with pytest.raises(ValueError):
        unit_index_at_line(TEST, 6)


def test_single_unit_keeps_setup_and_one_unit():
    src = single_unit_test(TEST, 1)
    ast.parse(src)
    assert "x = 2" in src and "== 4" in src
    assert "candidate(1) == 1" not in src and "i * i" not in src and "assert True" not in src


def test_single_unit_out_of_range():
    with pytest.raises(IndexError):
        single_unit_test(TEST, 9)


def test_unit_program_puts_check_after_model_code():
    program = unit_program('def f(a):\n    """doc"""\n', "def check(c):\n    pass\ndef f(a):\n    return a", TEST, 0, "f")
    ast.parse(program)
    assert program.rindex("def check(candidate)") > program.index("def check(c)")
    assert program.rstrip().endswith("check(f)")


def test_unit_programs_one_per_unit():
    programs = unit_programs('def f(a):\n    """doc"""\n', "def f(a):\n    return a", TEST, "f", "original")
    assert [p["key"] for p in programs] == ["original:0", "original:1", "original:2", "original:3"]
