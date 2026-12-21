"""Mechanical verbatim check of reader quotes against the reply text (reasoning + final code).

A quote is verbatim when, after collapsing whitespace only (case and punctuation kept), every piece of it between
explicit elisions ("..." or the ellipsis character) of at least MIN_WORDS words appears in the reply text. Surrounding
quotation marks are ignored. Anything else is a paraphrase and must never be presented as a quote.
"""
from __future__ import annotations

import re

MIN_WORDS = 3
_ELISION = re.compile(r"\.\.\.|\N{HORIZONTAL ELLIPSIS}|\[\.\.\.\]")
_STRIP = " \"'\N{LEFT DOUBLE QUOTATION MARK}\N{RIGHT DOUBLE QUOTATION MARK}"


def _ws(s: str) -> str:
    return " ".join(s.split())


def is_verbatim(quote: str, text: str) -> bool:
    flat = _ws(text)
    pieces = [_ws(p).strip(_STRIP) for p in _ELISION.split(quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    long_pieces = [p for p in pieces if len(p.split()) >= MIN_WORDS] or pieces
    return all(p in flat for p in long_pieces) and all(p in flat for p in pieces)


def check_annotations(anns: dict, texts: dict) -> dict:
    """anns: {opaque id: annotation with "quotes": {kind: str}}; texts: {opaque id: reply text}."""
    by_quote, kept, para = [], 0, 0
    for item in sorted(anns):
        for kind, q in sorted((anns[item].get("quotes") or {}).items()):
            ok = is_verbatim(str(q), texts[item])
            kept += ok
            para += not ok
            by_quote.append({"item": item, "kind": kind, "verbatim": ok, "text": str(q)})
    return {"total": kept + para, "verbatim": kept, "paraphrase": para, "by_quote": by_quote}
