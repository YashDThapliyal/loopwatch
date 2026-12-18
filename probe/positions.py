"""Token positions inside one attempt: where the reasoning is, the fractional points, and
the last token before code first appears anywhere in the reasoning.

All indices are absolute positions in prompt_token_ids + output_token_ids.
"""
import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
POINT_NAMES = ("prompt_last", "r25", "r50", "r75", "r100", "pre_code")
MEAN_NAMES = ("m25", "m50", "m75", "m100", "m_pre_code")

# Code anywhere in the reasoning: a fence, an inline backticked call, or a line that is a
# Python statement. Deliberately broad, so "before any code" is conservative.
CODE_PATTERN = re.compile(
    r"```[ \t]*(?:python|py)?[ \t]*\n"
    r"|(?<!`)`(?!`)[^`\n]*\w\([^`\n]*\)[^`\n]*(?<!`)`(?!`)"
    r"|^[ \t]*(?:def|class)[ \t]+\w+[ \t]*[(:]"
    r"|^[ \t]*(?:return\b|import[ \t]+\w|from[ \t]+[\w.]+[ \t]+import\b|assert\b|print\(|elif\b.*:[ \t]*$|else:[ \t]*$)"
    r"|^[ \t]*(?:for|while|if|with)\b[^\n]*:[ \t]*$"
    r"|^[ \t]*[A-Za-z_][\w.]*(?:\[[^\]\n]*\])?[ \t]*(?:[-+*/%]?=)(?!=)[ \t]*\S",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Positions:
    prompt_len: int
    reasoning_start: int  # absolute index of the first reasoning token
    reasoning_len: int  # number of reasoning tokens (end of reasoning marker excluded)
    points: tuple[int, ...]  # absolute indices, in POINT_NAMES order
    mean_ends: tuple[int, ...]  # reasoning tokens averaged (from start), in MEAN_NAMES order
    code_in_reasoning: bool
    code_token: int | None  # reasoning-relative index of the first code token


def reasoning_span(output_ids: Sequence[int], think_open: int, think_close: int, min_len: int = 4) -> tuple[int, int]:
    """(start, length) of the reasoning inside the output, relative to the output.

    The chat template may already have put the opening marker at the end of the prompt;
    if the output starts with it, the reasoning starts after it.
    """
    start = 1 if output_ids and output_ids[0] == think_open else 0
    try:
        end = list(output_ids).index(think_close, start)
    except ValueError as exc:
        raise ValueError("no end-of-reasoning marker in output") from exc
    if end - start < min_len:
        raise ValueError(f"reasoning too short to split ({end - start} tokens)")
    return start, end - start


TOKEN_POINT_PREFIX = "t"


@dataclass(frozen=True)
class TokenPositions:
    """Points at fixed numbers of reasoning tokens (MAIN_PLAN.md step 5)."""

    prompt_len: int
    reasoning_start: int  # absolute index of the first reasoning token
    reasoning_len: int  # reasoning tokens before the end-of-reasoning marker
    counts: tuple[int, ...]  # requested numbers of reasoning tokens
    points: tuple[int, ...]  # absolute indices: last prompt token, then one per count
    mean_ends: tuple[int, ...]  # reasoning tokens averaged for each count (capped at the reasoning end)
    reached: tuple[bool, ...]  # whether the reasoning has at least that many tokens
    forward_len: int  # tokens the forward pass needs (states are causal, later tokens never matter)

    @property
    def point_names(self) -> tuple[str, ...]:
        return ("prompt_last", *[f"{TOKEN_POINT_PREFIX}{c}" for c in self.counts])

    @property
    def mean_names(self) -> tuple[str, ...]:
        return tuple(f"m{c}" for c in self.counts)


def compute_token_positions(
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    think_open: int,
    think_close: int,
    counts: Sequence[int],
) -> TokenPositions:
    """Last prompt token, then the state after min(count, reasoning length) reasoning tokens.

    The reasoning end is the real end-of-reasoning marker, never code-like text.
    """
    if not counts or any(c <= 0 for c in counts) or list(counts) != sorted(counts):
        raise ValueError(f"counts must be positive and increasing, got {counts}")
    rel_start, n = reasoning_span(output_ids, think_open, think_close, min_len=1)
    start = len(prompt_ids) + rel_start
    ends = tuple(min(c, n) for c in counts)
    points = (start - 1, *[start + e - 1 for e in ends])
    return TokenPositions(len(prompt_ids), start, n, tuple(counts), points, ends,
                          tuple(n >= c for c in counts), start + ends[-1])


def first_code_char(text: str) -> int | None:
    match = CODE_PATTERN.search(text)
    return match.start() if match else None


def token_at_char(ids: Sequence[int], char: int, decode: Callable[[Sequence[int]], str]) -> int:
    """Smallest k such that decode(ids[:k+1]) reaches past `char`: the token holding that char."""
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(decode(ids[: mid + 1])) > char:
            hi = mid
        else:
            lo = mid + 1
    return lo


def fraction_end(n: int, fraction: float) -> int:
    """Number of reasoning tokens up to and including the point at `fraction` (at least 1)."""
    return max(1, math.ceil(n * fraction))


def compute_positions(
    prompt_ids: Sequence[int],
    output_ids: Sequence[int],
    decode: Callable[[Sequence[int]], str],
    think_open: int,
    think_close: int,
) -> Positions:
    rel_start, n = reasoning_span(output_ids, think_open, think_close)
    start = len(prompt_ids) + rel_start
    reasoning_ids = list(output_ids[rel_start : rel_start + n])
    char = first_code_char(decode(reasoning_ids))
    code_token = None if char is None else token_at_char(reasoning_ids, char, decode)
    # Tokens strictly before the first code token; all of them when there is no code.
    # If code starts at the very first token, nothing precedes it: fall back to the last prompt token.
    pre_code_count = n if code_token is None else code_token
    ends = [fraction_end(n, f) for f in FRACTIONS]
    pre_code_point = start + pre_code_count - 1 if pre_code_count > 0 else start - 1
    points = (start - 1, *[start + e - 1 for e in ends], pre_code_point)
    mean_ends = (*ends, pre_code_count)
    return Positions(len(prompt_ids), start, n, points, mean_ends, char is not None, code_token)
