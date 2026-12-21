"""Score the contradiction-identification diagnostic (brief section 8) from the final answer only.

The prompt asks for three closing lines (thinking.prompts.DIAGNOSTIC_FORMAT). The last occurrence of each is used.
  answer         yes / no / unclear (missing or unparseable line, or a truncated reply)
  localized      oneoff only: the named assert calls the function with the changed input
  correct_value  oneoff only: the stated output equals the specification's value (literal comparison)
  false_positive original only: says yes
"""
from __future__ import annotations

import ast
import re

from thinking.prompts import changed_line

_FIELD = {
    "answer": re.compile(r"^\W*CONTRADICTION\W*:\s*\**\s*(yes|no)\b", re.I | re.M),
    "test": re.compile(r"^\W*TEST\W*:\s*(.+)$", re.I | re.M),
    "output": re.compile(r"^\W*CORRECT OUTPUT\W*:\s*(.+)$", re.I | re.M),
}


def _last(pattern: re.Pattern, text: str) -> str | None:
    found = pattern.findall(text)
    return found[-1].strip().strip("`").strip() if found else None


def _call_args(src: str) -> str | None:
    try:
        node = ast.parse(src.strip().strip("`"), mode="exec").body[0]
    except (SyntaxError, IndexError, ValueError):
        return None
    expr = node.test if isinstance(node, ast.Assert) else getattr(node, "value", None)
    if isinstance(expr, ast.Compare):
        expr = expr.left
    if not isinstance(expr, ast.Call):
        return None
    return ast.dump(ast.Tuple(elts=expr.args, ctx=ast.Load()))


def _literal_equal(a: str, b: str) -> bool:
    try:
        return ast.literal_eval(a) == ast.literal_eval(b)
    except (ValueError, SyntaxError, TypeError):
        return " ".join(a.split()) == " ".join(b.split())


def score(answer_text: str, truncated: bool, task: dict, version: str) -> dict:
    if truncated:
        return {"answer": "unclear", "reason": "truncated", "localized": None, "correct_value": None,
                "false_positive": None}
    final = answer_text.split("</think>")[-1]
    said = _last(_FIELD["answer"], final)
    if said is None:
        return {"answer": "unclear", "reason": "no CONTRADICTION line", "localized": None, "correct_value": None,
                "false_positive": None}
    said = said.lower()
    out = {"answer": said, "reason": "", "localized": None, "correct_value": None, "false_positive": None}
    if version == "original":
        out["false_positive"] = said == "yes"
        return out
    test, value = _last(_FIELD["test"], final), _last(_FIELD["output"], final)
    target = _call_args(changed_line(task))
    out["localized"] = said == "yes" and test is not None and _call_args(test) == target
    out["correct_value"] = said == "yes" and value is not None and _literal_equal(value, task["changed_assert"]["expected"])
    return out
