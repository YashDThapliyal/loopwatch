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
from probe.positions import (
    MEAN_NAMES,
    POINT_NAMES,
    compute_positions,
    compute_token_positions,
)
from study.config import TOKEN_POINTS as TOKEN_COUNTS  # MAIN_PLAN.md step 5

MIN_MARGIN = 3.0  # nats per token between saved and shuffled tokens


def attempt_key(row: dict) -> str:
    if row.get("key"):
        return row["key"]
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


def token_positions_for(row: dict, tok, counts: tuple[int, ...] = TOKEN_COUNTS):
    return compute_token_positions(row["prompt_token_ids"], row["output_token_ids"], *think_ids(tok), counts)


def run_capture(row: dict, tok, model, layout: str = "fractions",
                counts: tuple[int, ...] = TOKEN_COUNTS) -> tuple[Reducer, object]:
    full = row["prompt_token_ids"] + row["output_token_ids"]
    if layout == "tokens":
        pos = token_positions_for(row, tok, counts)
        full = full[: pos.forward_len]  # causal: states up to the last point never see later tokens
    else:
        pos = positions_for(row, tok)
    reducer = Reducer(list(pos.points), pos.reasoning_start, list(pos.mean_ends))
    ids = torch.tensor([full], device=model.device)
    return capture(model, ids, row["loops"], reducer), pos


def checks(rows: list[dict], tok, model, out: Path, layout: str = "fractions",
           counts: tuple[int, ...] = TOKEN_COUNTS) -> bool:
    report, ok = {"loop_counts": [], "logprob": []}, True
    for loops in (1, 4):
        chosen = sorted((r for r in rows if r["loops"] == loops),
                        key=lambda r: len(r["prompt_token_ids"]) + len(r["output_token_ids"]))[:2]
        for row in chosen:
            reducer, _ = run_capture(row, tok, model, layout, counts)
            calls = {s: reducer.calls.get(s, 0) for s in RECURRENT_SITES}
            passed = all(c == loops for c in calls.values())
            ok &= passed
            report["loop_counts"].append({"key": attempt_key(row), "loops": loops, "calls": calls, "pass": passed})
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


def position_meta(pos, layout: str) -> dict:
    common = {"prompt_len": pos.prompt_len, "reasoning_start": pos.reasoning_start,
              "reasoning_len": pos.reasoning_len, "points": list(pos.points), "mean_ends": list(pos.mean_ends)}
    if layout == "tokens":
        return {**common, "point_names": list(pos.point_names), "mean_names": list(pos.mean_names),
                "counts": list(pos.counts), "reached": list(pos.reached), "forward_len": pos.forward_len}
    return {**common, "point_names": POINT_NAMES, "mean_names": MEAN_NAMES,
            "code_in_reasoning": pos.code_in_reasoning, "code_token": pos.code_token}


META_FIELDS = ("run", "loops", "task_id", "attempt", "group", "outcome", "y", "set")


def extract(rows: list[dict], tok, model, out: Path, layout: str = "fractions",
            counts: tuple[int, ...] = TOKEN_COUNTS) -> None:
    acts = out / "acts"
    acts.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows):
        key = attempt_key(row)
        if (acts / f"{key}.json").exists():
            continue
        t0 = time.time()
        reducer, pos = run_capture(row, tok, model, layout, counts)
        arrays = {}
        for site, r in reducer.results.items():
            arrays[f"{site}|points"] = r["points"].numpy().astype(np.float32)
            arrays[f"{site}|means"] = r["means"].numpy().astype(np.float32)
        np.savez_compressed(acts / f"{key}.npz", **arrays)
        meta = {k: row[k] for k in META_FIELDS if k in row}
        meta.update({"key": key, "layout": layout, **position_meta(pos, layout),
                     "output_len": len(row["output_token_ids"]), "seconds": round(time.time() - t0, 2)})
        (acts / f"{key}.json").write_text(json.dumps(meta))
        print(f"{i + 1}/{len(rows)} {key} len={pos.prompt_len + len(row['output_token_ids'])} "
              f"fwd={getattr(pos, 'forward_len', '-')} "
              f"{meta['seconds']}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["checks", "extract"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--attempts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0, help="only the first N attempts (local tests)")
    parser.add_argument("--layout", choices=["fractions", "tokens"], default="fractions")
    parser.add_argument("--counts", default=",".join(map(str, TOKEN_COUNTS)),
                        help="reasoning-token points for --layout tokens, e.g. 2000")
    args = parser.parse_args()
    counts = tuple(int(c) for c in args.counts.split(","))
    if not counts or any(c <= 0 for c in counts) or list(counts) != sorted(set(counts)):
        raise SystemExit("--counts must be increasing positive integers")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model = load(args.model)
    rows = load_attempts(args.attempts)
    if args.limit:
        rows = [r for r in rows if r["loops"] == 1][: args.limit] + [r for r in rows if r["loops"] == 4][: args.limit]
    if args.mode == "checks":
        return 0 if checks(rows, tok, model, out, args.layout, counts) else 1
    extract(rows, tok, model, out, args.layout, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
