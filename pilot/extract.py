"""Turn a model reply into code to run.

Rules:
- Code comes only from the final answer (the reply's text parts), never from reasoning.
  Reasoning that leaks into the text inside <think> tags is removed too.
- A reply that stopped at a token or context limit is "cut off" and yields no code.
- The last fenced Python block in the final answer is the code.
- With no fenced block, the whole answer counts as code only if it parses as Python
  and defines the target function at top level. Otherwise there is no code.
"""
from __future__ import annotations

import ast
import re

from inspect_ai.model import ChatMessageAssistant, ContentText

CUT_OFF_STOP_REASONS = frozenset({"max_tokens", "model_length"})
PYTHON_FENCE_LANGS = frozenset({"", "python", "py", "python3"})

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def is_cut_off(stop_reason: str | None) -> bool:
    return stop_reason in CUT_OFF_STOP_REASONS


def strip_inline_reasoning(text: str) -> str:
    """Remove reasoning that arrived inside the text instead of as a reasoning part."""
    cleaned = _THINK_BLOCK.sub("", text)
    close_at = cleaned.rfind(_THINK_CLOSE)
    if close_at != -1:
        cleaned = cleaned[close_at + len(_THINK_CLOSE):]
    open_at = cleaned.find(_THINK_OPEN)
    if open_at != -1:
        cleaned = cleaned[:open_at]
    return cleaned.strip()


def final_answer_text(message: ChatMessageAssistant | None) -> str:
    if message is None:
        return ""
    if isinstance(message.content, str):
        parts = [message.content]
    else:
        parts = [part.text for part in message.content if isinstance(part, ContentText)]
    return strip_inline_reasoning("\n".join(parts))


def defines_function(source: str, name: str) -> bool:
    """True if source parses as Python and defines `name` at top level."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        for node in tree.body
    )


def extract_code(answer_text: str, entry_point: str | None = None) -> str | None:
    blocks = [body for lang, body in _FENCE.findall(answer_text) if lang.lower() in PYTHON_FENCE_LANGS]
    if blocks:
        return blocks[-1]
    if "```" in answer_text or not entry_point:
        return None
    candidate = answer_text.strip()
    return candidate + "\n" if candidate and defines_function(candidate, entry_point) else None
