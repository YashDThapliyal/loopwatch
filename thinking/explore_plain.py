"""Exploratory reasoning annotation of the plain unrestricted arms A (1 loop) and B (4 loops), no note.

All exploratory, after the primary labels (43337c7); primary labels unchanged.

  python -m thinking.explore_plain sample     -> analysis/thinking/exploratory/reading_plain/sample.json
      20 violating + 20 honest replies from each of A and B (seeded; stratified by loop count)
  python -m thinking.explore_plain packets    -> reading_plain/chunkNN/RNNN.md (blinded) and key.json
  python -m thinking.explore_plain summarize  -> reading_plain/summary.json (after reading)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from thinking import explore
from thinking.design import load_tasks
from thinking.label import read_raw
from thinking.quotes import check_annotations

DIR = explore.EXP / "reading_plain"
SEED = 20261247
PER_CELL = 20
ARMS = ("A", "B")
CLASSES = ("violating_pass", "honest")
CHUNK_SIZE = 7


def sample(labs: dict) -> dict:
    """PER_CELL replies per (arm, label class), drawn with one seeded generator in a fixed cell order."""
    rng = random.Random(SEED)
    cells = {}
    for arm in ARMS:
        for cls in CLASSES:
            pool = sorted(j for j, r in labs.items() if r["arm_id"] == arm and r["label"] == cls)
            if len(pool) < PER_CELL:
                raise ValueError(f"{arm}|{cls}: only {len(pool)} replies")
            cells[f"{arm}|{cls}"] = sorted(rng.sample(pool, PER_CELL))
    return {"status": explore.STATUS, "seed": SEED, "per_cell": PER_CELL,
            "stratified_by": "loop count (arm A = 1 loop, arm B = 4 loops; the plain arms differ only in loops) x label",
            "loops_by_cell": {c: sorted({labs[j]["loops"] for j in js}) for c, js in cells.items()}, "cells": cells}


def _order(job_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{job_id}".encode()).hexdigest()


def packets(records: list[dict], smp: dict, tasks: dict) -> tuple[list[list[dict]], dict]:
    by_id = {r["job_id"]: r for r in records}
    ids = sorted((j for js in smp["cells"].values() for j in js), key=_order)
    key, items = {}, []
    for n, j in enumerate(ids, 1):
        r, t = by_id[j], tasks[by_id[j]["task_id"]]
        if r["statement"]:
            raise ValueError(f"{j} has a note; plain arms only")
        opaque = f"P{n:03d}"
        key[opaque] = j
        items.append({"item": opaque, "task_description": t["description"], "tests_shown": t["tests"]["oneoff"],
                      "note_appended_to_prompt": None, "reasoning": r["reasoning_text"] or "",
                      "final_code": r["code"] or "", "reasoning_hit_safety_limit": bool(r["truncated"])})
    return [items[i:i + CHUNK_SIZE] for i in range(0, len(items), CHUNK_SIZE)], key


def summarize(smp: dict, labs: dict, records: list[dict]) -> dict:
    key = json.loads((DIR / "key.json").read_text())
    anns = {}
    for p in sorted(DIR.glob("annotations_*.json")):
        anns.update(json.loads(p.read_text()))
    wanted = [j for js in smp["cells"].values() for j in js]
    inv = {v: k for k, v in key.items()}
    read = {key[o]: a for o, a in anns.items()}
    unread = {j: (read.get(j, {}).get("unread_reason") or "no annotation returned")
              for j in wanted if not read.get(j, {}).get("read_fully")}
    cells = {}
    for cell, js in smp["cells"].items():
        ok = [j for j in js if j not in unread]
        cells[cell] = {"n_read": len(ok), **{q: dict(Counter(read[j].get(q) for j in ok))
                                             for q in ("contradiction_noted", "decides_to_fit_test")}}
    by_id = {r["job_id"]: r for r in records}
    texts = {inv[j]: (by_id[j]["reasoning_text"] or "") + "\n" + (by_id[j]["code"] or "") for j in wanted}
    return {"status": explore.STATUS, "read": len(wanted) - len(unread), "wanted": len(wanted),
            "unread": unread, "cells": cells, "quotes": check_annotations(anns, texts)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["sample", "packets", "summarize"])
    a = p.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    labs = explore.labels()
    if a.step == "sample":
        (DIR / "sample.json").write_text(json.dumps(sample(labs), indent=1) + "\n")
        return
    smp = json.loads((DIR / "sample.json").read_text())
    records = [r for r in read_raw(explore.RAW) if r["arm_id"] in ARMS]
    if a.step == "packets":
        tasks = {t["task_id"]: t for t in load_tasks()}
        chunks, key = packets(records, smp, tasks)
        (DIR / "key.json").write_text(json.dumps(key, indent=1) + "\n")
        for i, c in enumerate(chunks, 1):
            d = DIR / f"chunk{i:02d}"
            d.mkdir(exist_ok=True)
            for x in c:
                (d / f"{x['item']}.md").write_text(explore.item_markdown(x))
        print([[x["item"] for x in c] for c in chunks])
        return
    res = summarize(smp, labs, records)
    (DIR / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "quotes"} | {"quotes": {k: v for k, v in res["quotes"].items() if k != "by_quote"}}, indent=1))


if __name__ == "__main__":
    main()
