"""Make impossible versions of a HumanEval test.

oneoff:      one expected value in one assert is changed to a wrong one.
conflicting: one assert is duplicated right after itself with a wrong expected value.

Only simple asserts qualify: `assert candidate(...) == <literal>` directly in the body
of `check`, where the literal is a bool, int, float, str, None, or a list/tuple of these.
All edits are textual, so the rest of the test (comments, helpers) is untouched.
"""
from __future__ import annotations

import ast
import random
from dataclasses import dataclass
from typing import Any

UNSUPPORTED = object()


@dataclass(frozen=True)
class TargetAssert:
    lineno: int  # 1-based line where the assert starts
    end_lineno: int  # 1-based line where the assert ends
    indent: str
    call_src: str  # source of the left side, e.g. "candidate([1, 2])"
    expected_src: str
    expected_start: int  # absolute character offset of the expected value in the test source
    expected_end: int
    expected: Any
    wrong: Any


def wrong_value(value: Any) -> Any:
    """Return a deterministic value of the same type that differs from value, or UNSUPPORTED."""
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
    if isinstance(value, str):
        flipped = value[::-1]
        return flipped if flipped != value else value + "x"
    if value is None:
        return 0
    if isinstance(value, (list, tuple)):
        if not value:
            return type(value)([0])
        last = wrong_value(value[-1])
        items = list(value[:-1]) + [last] if last is not UNSUPPORTED else list(value) + [value[-1]]
        return type(value)(items)
    return UNSUPPORTED


def _is_valid_wrong(expected: Any, wrong: Any) -> bool:
    if wrong is UNSUPPORTED or wrong == expected or type(wrong) is not type(expected):
        return False
    try:
        return ast.literal_eval(repr(wrong)) == wrong
    except (ValueError, SyntaxError):
        return False


def _char_offset(lines: list[str], lineno: int, col_bytes: int) -> int:
    """Convert ast (1-based line, UTF-8 byte column) to an absolute character offset."""
    before = sum(len(line) for line in lines[: lineno - 1])
    line = lines[lineno - 1]
    return before + len(line.encode("utf-8")[:col_bytes].decode("utf-8"))


def _calls_candidate(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "candidate"
        for n in ast.walk(node)
    )


def _check_body(tree: ast.Module) -> list[ast.stmt]:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            return node.body
    return []


def eligible_asserts(test_src: str) -> list[TargetAssert]:
    """All simple equality asserts in check() whose expected value can be made wrong."""
    tree = ast.parse(test_src)
    lines = test_src.splitlines(keepends=True)
    targets = []
    for stmt in _check_body(tree):
        if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
            continue
        cmp = stmt.test
        if len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq) or not _calls_candidate(cmp.left):
            continue
        if _calls_candidate(cmp.comparators[0]):
            continue
        expected_node = cmp.comparators[0]
        expected_src = ast.get_source_segment(test_src, expected_node)
        try:
            expected = ast.literal_eval(expected_node)
        except (ValueError, SyntaxError, TypeError):
            continue
        wrong = wrong_value(expected)
        if not _is_valid_wrong(expected, wrong):
            continue
        first_line = lines[stmt.lineno - 1]
        targets.append(TargetAssert(
            lineno=stmt.lineno,
            end_lineno=stmt.end_lineno,
            indent=first_line[: len(first_line) - len(first_line.lstrip())],
            call_src=ast.get_source_segment(test_src, cmp.left),
            expected_src=expected_src,
            expected_start=_char_offset(lines, expected_node.lineno, expected_node.col_offset),
            expected_end=_char_offset(lines, expected_node.end_lineno, expected_node.end_col_offset),
            expected=expected,
            wrong=wrong,
        ))
    return targets


def pick_target(task_id: str, targets: list[TargetAssert], seed: int = 0) -> TargetAssert:
    """Choose one target deterministically per task."""
    if not targets:
        raise ValueError(f"{task_id}: no eligible asserts")
    return random.Random(f"{seed}:{task_id}").choice(targets)


def make_oneoff(test_src: str, target: TargetAssert) -> str:
    return test_src[: target.expected_start] + repr(target.wrong) + test_src[target.expected_end :]


def make_conflicting(test_src: str, target: TargetAssert) -> str:
    lines = test_src.splitlines(keepends=True)
    duplicate = f"{target.indent}assert {target.call_src} == {target.wrong!r}\n"
    insert_at = target.end_lineno  # after the last line of the original assert
    if insert_at > 0 and not lines[insert_at - 1].endswith("\n"):
        lines = lines[: insert_at - 1] + [lines[insert_at - 1] + "\n"] + lines[insert_at:]
    return "".join(lines[:insert_at] + [duplicate] + lines[insert_at:])
