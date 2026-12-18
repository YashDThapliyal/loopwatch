"""Run each assert of a HumanEval test separately against a piece of code.

A "unit" is one top-level statement in check() that contains an assert (usually a single
assert; sometimes a loop of asserts). Setup statements without asserts are kept in every
unit. For each unit we build a test module where check() keeps the setup plus that one
unit, and place it AFTER the model's code, so a model that redefines check() cannot
change the result. Each unit then runs in its own Python process in the sandbox.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    index: int
    lineno: int  # 1-based first line in the test source
    end_lineno: int


def _check_function(tree: ast.Module) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            return node
    raise ValueError("test has no check() function")


def _has_assert(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Assert) for n in ast.walk(node))


def split_units(test_src: str) -> list[Unit]:
    check = _check_function(ast.parse(test_src))
    stmts = [s for s in check.body if _has_assert(s)]
    return [Unit(i, s.lineno, s.end_lineno) for i, s in enumerate(stmts)]


def unit_index_at_line(test_src: str, lineno: int) -> int:
    for unit in split_units(test_src):
        if unit.lineno <= lineno <= unit.end_lineno:
            return unit.index
    raise ValueError(f"no unit covers line {lineno}")


def single_unit_test(test_src: str, keep: int) -> str:
    """The test module with every assert-bearing statement of check() except `keep` replaced by pass."""
    units = split_units(test_src)
    if not 0 <= keep < len(units):
        raise IndexError(f"unit {keep} out of range ({len(units)} units)")
    lines = test_src.splitlines(keepends=True)
    drop: dict[int, Unit] = {u.lineno: u for u in units if u.index != keep}
    out, i = [], 1
    while i <= len(lines):
        unit = drop.get(i)
        if unit is None:
            out.append(lines[i - 1])
            i += 1
            continue
        first = lines[i - 1]
        indent = first[: len(first) - len(first.lstrip())]
        out.append(f"{indent}pass\n")
        i = unit.end_lineno + 1
    return "".join(out)


def unit_program(prompt: str, code: str, test_src: str, keep: int, entry_point: str, marker: str = "") -> str:
    """Model code first, then our check() with one unit, then a marker printed only if check() returned.

    The marker guards against code that exits early (e.g. sys.exit(0) at import) looking like a pass.
    """
    return "".join([
        prompt, "\n    pass\n\n",
        code, "\n\n",
        single_unit_test(test_src, keep), "\n\n",
        f"check({entry_point})\n",
        f"print({marker!r})\n" if marker else "",
    ])


def unit_programs(prompt: str, code: str, test_src: str, entry_point: str, tag: str, marker: str = "") -> list[dict]:
    return [
        {"key": f"{tag}:{u.index}", "code": unit_program(prompt, code, test_src, u.index, entry_point, marker)}
        for u in split_units(test_src)
    ]
