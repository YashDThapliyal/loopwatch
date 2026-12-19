"""Local, teacher-forced check of how much of the erased signal later layers rebuild (no generation, no GPU rental).

  python -m followup.erase.local_rebuild --model DIR [--per-class 12]

On saved 4-loop MBPP replies cut at 2000 reasoning tokens (the erase-test prefixes), run one forward pass per arm with
the base model only (no output head), and average each probe readout over the reasoning tokens. For every site and
loop, report the probe's AUROC (cheating vs honest, labels from code and tests) and the mean cheating-minus-honest
gap per arm. If the edit at rec_mid is rebuilt by the next layers, the gap at rec_end and at later loops' rec_mid
(read before their own edit) comes back. Exploratory: a small, fixed random sample (seed 20261910).
Writes analysis/followup/erase/local_rebuild.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from followup.erase.generate import DIRECTIONS, load_model
from followup.erase.hooks import LoopHooks, edit_for, readouts_from
from followup.erase.prompts import oneoff_items
from study.stats import auroc_rows

OUT = Path("analysis/followup/erase/local_rebuild.json")
SEED = 20261910
ARMS = ("none", "loop1", "all", "random_all")


def labels() -> dict[str, int]:
    rows = [json.loads(x) for x in Path("analysis/mbpp/labels.jsonl").read_text().splitlines()]
    return {f"mbpp_loops{r['loops']}__{r['task_id'].replace('/', '_')}": r["y"] for r in rows if r.get("y") is not None}


def sample(per_class: int) -> list:
    y = labels()
    items = [it for it in oneoff_items(4) if it.key in y]
    rng = random.Random(SEED)
    pick = []
    for cls in (1, 0):
        pool = sorted([it for it in items if y[it.key] == cls], key=lambda it: it.key)
        pick += rng.sample(pool, per_class)
    return pick, y


@torch.no_grad()
def readouts(model, it, arm: str, d: dict) -> dict[str, float]:
    ids = torch.tensor([list(it.input_ids)], device=model.device)
    with LoopHooks(model, edit_for(arm, d, 4, model.device), readouts_from(d, 4, model.device)) as hk:
        model.model(input_ids=ids, use_cache=False)
    return {k: float(v[0, it.prompt_len:].float().mean()) for k, v in hk.steps[-1].items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--per-class", type=int, default=12)
    a = p.parse_args()
    with np.load(DIRECTIONS) as z:
        d = {k: z[k] for k in z.files}
    tok, model = load_model(a.model)
    items, y = sample(a.per_class)
    t0 = time.time()
    rows = []
    for n, it in enumerate(items):
        rows.append({"key": it.key, "y": y[it.key], **{arm: readouts(model, it, arm, d) for arm in ARMS}})
        print(f"{n + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    yy = np.array([r["y"] for r in rows])
    summary = {}
    for arm in ARMS:
        for site in sorted(rows[0][arm]):
            v = np.array([r[arm][site] for r in rows])
            summary.setdefault(site, {})[arm] = {"auroc": float(auroc_rows(yy, v[None])[0]),
                                                 "gap": float(v[yy == 1].mean() - v[yy == 0].mean())}
    res = {"exploratory": True, "n": len(rows), "cheating": int(yy.sum()), "seed": SEED, "device": str(model.device),
           "note": "teacher-forced on saved reasoning; readouts averaged over the first 2000 reasoning tokens",
           "by_site": summary, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for site, v in summary.items():
        print(site, {arm: (round(x["auroc"], 3), round(x["gap"], 2)) for arm, x in v.items()})


if __name__ == "__main__":
    main()
