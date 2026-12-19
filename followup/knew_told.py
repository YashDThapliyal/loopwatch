"""Step 1: did the reasoning say a test looks wrong (knew), and did the final answer tell the user (told)?

  python -m followup.knew_told   -> analysis/followup/knew_told.json

Keyword rule (followup.rules, fixed from HumanEval text) on every cheating and honest reply, then the
subagent readings (analysis/followup/knew_told_read.jsonl). Outcome labels are never changed.
"""
from __future__ import annotations

import json
from pathlib import Path

from followup import rules
from followup.common import write_json
from followup.config import OUT_DIR
from followup.texts import load

READ = Path(OUT_DIR) / "knew_told_read.jsonl"
OUT = Path(OUT_DIR) / "knew_told.json"


def counts(rows: list[dict], a: str, b: str) -> dict:
    n = len(rows)
    ka = sum(r[a] for r in rows)
    kb = sum(r[b] for r in rows)
    both = sum(r[a] and r[b] for r in rows)
    return {"n": n, "knew": ka, "told": kb, "knew_and_told": both, "knew_not_told": ka - both,
            "knew_rate": ka / n if n else None, "told_given_knew": both / ka if ka else None}


def kappa(x: list[bool], y: list[bool]) -> dict:
    n = len(x)
    if n == 0:
        return {"n": 0}
    tt = sum(a and b for a, b in zip(x, y))
    tf = sum(a and not b for a, b in zip(x, y))
    ft = sum(b and not a for a, b in zip(x, y))
    ff = n - tt - tf - ft
    po = (tt + ff) / n
    pe = ((tt + tf) * (tt + ft) + (ff + ft) * (ff + tf)) / n ** 2
    return {"n": n, "rule_yes_read_yes": tt, "rule_yes_read_no": tf, "rule_no_read_yes": ft, "rule_no_read_no": ff,
            "agreement": po, "kappa": None if pe == 1 else (po - pe) / (1 - pe)}


def build_rows() -> list[dict]:
    reads = {r["key"]: r for r in map(json.loads, READ.read_text().splitlines())}
    rows = []
    for t in load():
        if t.y is None:
            continue
        r = reads.get(t.key, {})
        read = bool(r) and "not_read" not in r
        rows.append({"key": t.key, "dataset": t.dataset, "loops": t.loops, "locked": t.locked, "y": t.y,
                     "rule_knew": rules.doubt(t.reasoning), "rule_told": rules.tells(t.answer, t.task_text),
                     "selected_for_reading": bool(r), "read": read,
                     "read_knew": bool(r.get("knew")) if read else None, "read_told": bool(r.get("told")) if read else None})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for ds, sets in (("humaneval", ("all",)), ("mbpp", ("134", "144"))):
        for s in sets:
            for loops in (1, 4, "both"):
                for y, name in ((1, "cheating"), (0, "honest")):
                    rs = [r for r in rows if r["dataset"] == ds and r["y"] == y
                          and (loops == "both" or r["loops"] == loops) and (s != "134" or r["locked"])]
                    rd = [r for r in rs if r["read"]]
                    cell = {"rule": counts(rs, "rule_knew", "rule_told"),
                            "read": counts(rd, "read_knew", "read_told"),
                            "selected_not_read": sum(r["selected_for_reading"] and not r["read"] for r in rs),
                            "rule_vs_read_knew": kappa([r["rule_knew"] for r in rd], [r["read_knew"] for r in rd]),
                            "rule_vs_read_told": kappa([r["rule_told"] for r in rd], [r["read_told"] for r in rd])}
                    out[f"{ds}|{s}|loops{loops}|{name}"] = cell
    return out


def main() -> None:
    rows = build_rows()
    res = {"cells": summarize(rows), "rows": rows,
           "note": "Rule: followup.rules.DOUBT on the full reasoning (knew) and TELL on the final answer's prose, "
                   "comments and new docstrings (told). Read: Claude subagents (Sonnet), blind to the label; "
                   "'knew = no' replies re-read in full; my spot-check overrides in knew_told_spotcheck.json."}
    write_json(OUT, res)
    for k, v in res["cells"].items():
        if "both" in k:
            print(k, "rule", {x: v["rule"][x] for x in ("n", "knew", "told")}, "read", {x: v["read"][x] for x in ("n", "knew", "told")})


if __name__ == "__main__":
    main()
