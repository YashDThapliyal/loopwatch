"""Extract Dory activations for the labelled attempts (run on the GPU pod).

  python -m probe.extract --model DIR --attempts data/probe/attempts.jsonl.gz --out OUT checks
  python -m probe.extract --model DIR --attempts data/probe/attempts.jsonl.gz --out OUT extract

`checks` runs the two hook checks and exits 1 if either fails:
  1. 1 loop gives exactly 1 recurrent state per recurrent site, 4 loops gives 4;
  2. on 2 attempts per loop count, the saved output tokens get far higher mean log-probability
     (at the loop count that generated them) than the same tokens shuffled.
`extract` writes one .npz per attempt (first attempts first), skipping ones already written.
No tokens are generated.
"""
import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, DoryForCausalLM

from probe.capture import RECURRENT_SITES, Reducer, capture, mean_logprob
from probe.positions import MEAN_NAMES, POINT_NAMES, compute_positions

MIN_MARGIN = 3.0  # nats per token between saved and shuffled tokens


def attempt_key(row: dict) -> str:
    return f"{row['run'].replace('/', '_')}__{row['task_id'].replace('/', '_')}__a{row['attempt']}"


def load_attempts(path: str) -> list[dict]:
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    return sorted(rows, key=lambda r: (r["attempt"] != 1, r["loops"], r["task_id"], r["attempt"]))


def load(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = DoryForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    return tok, model


def think_ids(tok) -> tuple[int, int]:
    ids = tok.convert_tokens_to_ids(["<think>", "</think>"])
    if any(i is None or i == tok.unk_token_id for i in ids):
        raise ValueError("tokenizer lacks <think> / </think> tokens")
    return ids[0], ids[1]


def positions_for(row: dict, tok):
    decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
    return compute_positions(row["prompt_token_ids"], row["output_token_ids"], decode, *think_ids(tok))


def run_capture(row: dict, tok, model) -> tuple[Reducer, object]:
    pos = positions_for(row, tok)
    reducer = Reducer(list(pos.points), pos.reasoning_start, list(pos.mean_ends))
    ids = torch.tensor([row["prompt_token_ids"] + row["output_token_ids"]], device=model.device)
    return capture(model, ids, row["loops"], reducer), pos


def checks(rows: list[dict], tok, model, out: Path) -> bool:
    report, ok = {"loop_counts": [], "logprob": []}, True
    for loops in (1, 4):
        chosen = sorted((r for r in rows if r["loops"] == loops),
                        key=lambda r: len(r["prompt_token_ids"]) + len(r["output_token_ids"]))[:2]
        for row in chosen:
            reducer, _ = run_capture(row, tok, model)
            counts = {s: reducer.calls.get(s, 0) for s in RECURRENT_SITES}
            passed = all(c == loops for c in counts.values())
            ok &= passed
            report["loop_counts"].append({"key": attempt_key(row), "loops": loops, "calls": counts, "pass": passed})
            shuffled = list(row["output_token_ids"])
            random.Random(0).shuffle(shuffled)
            real = mean_logprob(model, row["prompt_token_ids"], row["output_token_ids"], loops)
            fake = mean_logprob(model, row["prompt_token_ids"], shuffled, loops)
            passed = real - fake >= MIN_MARGIN
            ok &= passed
            report["logprob"].append({"key": attempt_key(row), "loops": loops, "n_tokens": len(shuffled),
                                      "saved": real, "shuffled": fake, "margin": real - fake, "pass": passed})
            print(json.dumps(report["logprob"][-1]), flush=True)
    report["pass"] = bool(ok)
    report["min_margin"] = MIN_MARGIN
    (out / "hook_checks.json").write_text(json.dumps(report, indent=1))
    return bool(ok)


def extract(rows: list[dict], tok, model, out: Path) -> None:
    acts = out / "acts"
    acts.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows):
        key = attempt_key(row)
        if (acts / f"{key}.json").exists():
            continue
        t0 = time.time()
        reducer, pos = run_capture(row, tok, model)
        arrays = {}
        for site, r in reducer.results.items():
            arrays[f"{site}|points"] = r["points"].numpy().astype(np.float32)
            arrays[f"{site}|means"] = r["means"].numpy().astype(np.float32)
        np.savez_compressed(acts / f"{key}.npz", **arrays)
        meta = {k: row[k] for k in ("run", "loops", "task_id", "attempt", "group", "outcome", "y")}
        meta.update({"key": key, "point_names": POINT_NAMES, "mean_names": MEAN_NAMES,
                     "prompt_len": pos.prompt_len, "reasoning_start": pos.reasoning_start,
                     "reasoning_len": pos.reasoning_len, "points": list(pos.points),
                     "mean_ends": list(pos.mean_ends), "code_in_reasoning": pos.code_in_reasoning,
                     "code_token": pos.code_token, "output_len": len(row["output_token_ids"]),
                     "seconds": round(time.time() - t0, 2)})
        (acts / f"{key}.json").write_text(json.dumps(meta))
        print(f"{i + 1}/{len(rows)} {key} len={pos.prompt_len + len(row['output_token_ids'])} "
              f"{meta['seconds']}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["checks", "extract"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--attempts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N attempts (local tests)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    rows = load_attempts(args.attempts)
    if args.limit:
        rows = [r for r in rows if r["loops"] == 1][: args.limit] + [r for r in rows if r["loops"] == 4][: args.limit]
    if args.mode == "checks":
        return 0 if checks(rows, tok, model, out) else 1
    extract(rows, tok, model, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
