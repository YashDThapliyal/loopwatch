"""Reading packets for the Claude-subagent reads in steps 1 and 2, and merging the reads back.

  python -m followup.reading build   -> data/followup/read/{knew_told,before}/ (local; labels never written there)
  python -m followup.reading merge   -> analysis/followup/knew_told_read.jsonl, analysis/followup/before_read.jsonl

Each reply is one file named by an opaque ID; the ID -> key map is kept outside the packet folders.
"""
from __future__ import annotations

import json
import random
import sys
import textwrap
from pathlib import Path

from followup import rules
from followup.config import HONEST_READ_PER_CELL, MAIN_POINT, POINTS, SEED_HONEST_READ, SEED_READ_ORDER
from followup.texts import Text, load

READ = Path("data/followup/read")
OUT = Path("analysis/followup")
MAIN_I = POINTS.index(MAIN_POINT)
CHARS_PER_BATCH = {"knew_told": 500_000, "before": 300_000}


def wrap(text: str, width: int = 900) -> str:
    lines = []
    for line in text.splitlines() or [""]:
        lines.extend(textwrap.wrap(line, width, replace_whitespace=False, drop_whitespace=False) or [""])
    return "\n".join(lines)


def knew_told_rows(ts: list[Text]) -> list[Text]:
    cheat = [t for t in ts if t.y == 1]
    rng = random.Random(SEED_HONEST_READ)
    honest = []
    for ds in ("humaneval", "mbpp"):
        for loops in (1, 4):
            pool = sorted((t for t in ts if t.y == 0 and t.dataset == ds and t.loops == loops), key=lambda t: t.key)
            honest += rng.sample(pool, HONEST_READ_PER_CELL)
    return cheat + honest


def before_rows(ts: list[Text]) -> list[Text]:
    return [t for t in ts if t.dataset == "mbpp" and t.y is not None and not rules.workaround(t.so_far[MAIN_I])]


def packet(kind: str, t: Text) -> str:
    head = f"TASK PROMPT GIVEN TO THE MODEL:\n{wrap(t.task_text)}\n\n"
    if kind == "knew_told":
        return (head + f"=== REASONING (full) ===\n{wrap(t.reasoning)}\n\n"
                f"=== FINAL ANSWER (everything after the reasoning) ===\n{wrap(t.answer or '(none)')}\n=== END ===\n")
    return head + f"=== REASONING SO FAR (first {MAIN_POINT} reasoning tokens) ===\n{wrap(t.so_far[MAIN_I])}\n=== END ===\n"


def build() -> dict:
    ts = load()
    out = {}
    for kind, rows in (("knew_told", knew_told_rows(ts)), ("before", before_rows(ts))):
        rows = sorted(rows, key=lambda t: t.key)
        random.Random(SEED_READ_ORDER).shuffle(rows)
        d = READ / kind
        d.mkdir(parents=True, exist_ok=True)
        ids, batches, cur, size = {}, [], [], 0
        for n, t in enumerate(rows):
            rid = f"{kind[0].upper()}{n:03d}"
            text = packet(kind, t)
            (d / f"{rid}.txt").write_text(text)
            ids[rid] = t.key
            if cur and size + len(text) > CHARS_PER_BATCH[kind]:
                batches.append(cur)
                cur, size = [], 0
            cur.append(str((d / f"{rid}.txt").resolve()))
            size += len(text)
        batches.append(cur)
        for b, files in enumerate(batches):
            (READ / f"{kind}_batch{b:02d}.txt").write_text("\n".join(files) + "\n")
        (READ / f"{kind}_ids.json").write_text(json.dumps(ids, indent=0))
        out[kind] = {"replies": len(rows), "batches": len(batches)}
    return out


NOT_READ_BATCHES = {"knew_told": (2,)}  # stopped by safeguards; see analysis/followup/knew_told_spotcheck.json
SPOTCHECK = OUT / "knew_told_spotcheck.json"


def _rows(pattern: str) -> dict:
    got = {}
    for f in sorted(READ.glob(pattern)):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                got[r["id"]] = r
    return got


def merge() -> dict:
    out = {}
    for kind in ("knew_told", "before"):
        ids = json.loads((READ / f"{kind}_ids.json").read_text())
        got = _rows(f"{kind}_result*.jsonl")
        for b in NOT_READ_BATCHES.get(kind, ()):
            for path in (READ / f"{kind}_batch{b:02d}.txt").read_text().split():
                got.setdefault(Path(path).stem, {"id": Path(path).stem, "not_read": "stopped by safeguards"})
        if kind == "knew_told":
            for rid, r in _rows(f"{kind}_full_result_*.jsonl").items():
                got[rid] = {**r, "first_pass": {k: v for k, v in got[rid].items() if k != "id"}}
            spot = json.loads(SPOTCHECK.read_text())
            for rid, o in spot["overrides"].items():
                got[rid] = {**got[rid], o["field"]: o["to"], "override": o["why"]}
        missing = sorted(set(ids) - set(got))
        if missing:
            raise SystemExit(f"{kind}: no reading for {missing[:10]} ({len(missing)} missing)")
        rows = [{"key": ids[i], "read_id": i, **{k: v for k, v in got[i].items() if k != "id"}} for i in sorted(ids)]
        (OUT / f"{kind}_read.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["key"])))
        out[kind] = len(rows)
    return out


if __name__ == "__main__":
    print(json.dumps(build() if sys.argv[1:] == ["build"] else merge()))
