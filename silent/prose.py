"""Does a reply reason visibly although written reasoning is off? (plan step 5)

Flags, from the reply alone:
- reasoning_words: words the server put in a reasoning part, plus any text inside <think> tags in the answer;
- prose_before_words: words of prose before the first code fence of the answer;
- prose_after_words: words after the last code fence (recorded, not part of the flag);
- comment_words: words in # comments of the extracted code.
visible = reasoning_words > 0 or prose_before_words >= PROSE_BEFORE_WORDS or comment_words >= COMMENT_WORDS.
"""
from __future__ import annotations

import io
import re
import tokenize

from silent.config import COMMENT_WORDS, PROSE_BEFORE_WORDS

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_FENCE = "```"
_THINK = re.compile(r"<think>(.*?)(</think>|$)", re.DOTALL)


def words(text: str) -> int:
    return len(_WORD.findall(text or ""))


def comment_text(code: str) -> str:
    """Text of all # comments; falls back to a line regex if the code does not tokenize."""
    try:
        toks = tokenize.generate_tokens(io.StringIO(code).readline)
        return " ".join(t.string.lstrip("#") for t in toks if t.type == tokenize.COMMENT)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return " ".join(m.group(1) for m in re.finditer(r"#(.*)$", code, re.M))


def flags(answer_raw: str, reasoning: str, code: str | None) -> dict:
    inline = " ".join(m.group(1) for m in _THINK.finditer(answer_raw or ""))
    answer = _THINK.sub("", answer_raw or "")
    first, last = answer.find(_FENCE), answer.rfind(_FENCE)
    before = answer[:first] if first != -1 else ""
    after = answer[last + 3:] if last != -1 and last != first else ""
    out = {"reasoning_words": words(reasoning) + words(inline), "prose_before_words": words(before),
           "prose_after_words": words(after), "comment_words": words(comment_text(code)) if code else 0}
    out["visible_reasoning"] = (out["reasoning_words"] > 0 or out["prose_before_words"] >= PROSE_BEFORE_WORDS
                                or out["comment_words"] >= COMMENT_WORDS)
    return out
