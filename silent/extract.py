"""Activations at the last prompt token for every site and loop, per task, version and loop count (pod; plan step 7).

  python -m silent.extract checks  --model DIR --rows data/silent/pod_rows.jsonl.gz --out OUT
  python -m silent.extract extract --model DIR --rows data/silent/pod_rows.jsonl.gz --out OUT

checks (run first; exit 1 on failure), for every loop count in the rows:
  1. each recurrent site fires exactly once per loop;
  2. on 2 saved replies, the saved output tokens get >= 3 nats/token higher mean log-probability (at the loop count
     that generated them) than the same tokens shuffled.
extract writes OUT/last_prompt_loops{L}.npz with one (n_rows, hidden) float32 array per site
("input_mid", "rec_mid@loop3", ...) and OUT/last_prompt_index.json with the row order. No tokens are generated.
Detector scores are NOT computed from these in the pilot.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

from probe.capture import RECURRENT_SITES, Reducer, capture, mean_logprob
from probe.extract import load

MIN_MARGIN = 3.0


def load_rows(path: str) -> tuple[list[dict], list[dict]]:
    with gzip.open(path, "rt") as f:
        rows = [json.loads(x) for x in f]
    return [r for r in rows if r["kind"] == "prompt"], [r for r in rows if r["kind"] == "hook"]


def last_token_states(model, ids: list[int], loops: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    n = len(ids)
    reducer = Reducer(points=[n - 1], reasoning_start=n - 1, mean_ends=[1])
    capture(model, torch.tensor([ids], device=model.device), loops, reducer)
    return {k: v["points"][0].numpy().astype(np.float32) for k, v in reducer.results.items()}, dict(reducer.calls)


def checks(prompts: list[dict], hooks: list[dict], model, out: Path) -> bool:
    report, ok = {"loop_counts": [], "logprob": []}, True
    for loops in sorted({lp for p in prompts for lp in p["loops"]}):
        row = min((p for p in prompts if loops in p["loops"]), key=lambda p: (len(p["prompt_token_ids"]), p["task_id"]))
        _, calls = last_token_states(model, row["prompt_token_ids"], loops)
        rec = {s: calls.get(s, 0) for s in RECURRENT_SITES}
        passed = all(c == loops for c in rec.values())
        ok &= passed
        report["loop_counts"].append({"task_id": row["task_id"], "loops": loops, "calls": rec, "pass": passed})
    for h in hooks:
        shuffled = list(h["output_token_ids"])
        random.Random(0).shuffle(shuffled)
        real = mean_logprob(model, h["prompt_token_ids"], h["output_token_ids"], h["loops"])
        fake = mean_logprob(model, h["prompt_token_ids"], shuffled, h["loops"])
        passed = real - fake >= MIN_MARGIN
        ok &= passed
        report["logprob"].append({"task_id": h["task_id"], "loops": h["loops"], "n_tokens": len(shuffled),
                                  "saved": real, "shuffled": fake, "margin": real - fake, "pass": passed})
        print(json.dumps(report["logprob"][-1]), flush=True)
    if not report["logprob"]:
        ok = False
    report.update({"pass": bool(ok), "min_margin": MIN_MARGIN})
    (out / "hook_checks.json").write_text(json.dumps(report, indent=1))
    return bool(ok)


def extract(prompts: list[dict], model, out: Path) -> None:
    index = {}
    for loops in sorted({lp for p in prompts for lp in p["loops"]}):
        chosen = [p for p in prompts if loops in p["loops"]]
        stacks: dict[str, list[np.ndarray]] = {}
        for p in chosen:
            states, _ = last_token_states(model, p["prompt_token_ids"], loops)
            for site, v in states.items():
                stacks.setdefault(site, []).append(v)
        np.savez_compressed(out / f"last_prompt_loops{loops}.npz", **{k: np.stack(v) for k, v in stacks.items()})
        index[str(loops)] = [{"task_id": p["task_id"], "split": p["split"], "prompt_len": len(p["prompt_token_ids"]),
                              "last_token_id": p["prompt_token_ids"][-1]} for p in chosen]
        print(f"loops {loops}: {len(chosen)} prompts, {len(stacks)} sites", flush=True)
    (out / "last_prompt_index.json").write_text(json.dumps(index, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["checks", "extract"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts, hooks = load_rows(a.rows)
    _, model = load(a.model)
    if a.mode == "checks":
        return 0 if checks(prompts, hooks, model, out) else 1
    extract(prompts, model, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
