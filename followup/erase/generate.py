"""Erase test driver (runs on the GPU pod only after approval; see ERASE_PLAN.md).

  python -m followup.erase.generate --model DIR --out OUT --arms all,random_all [--split oneoff|original]
         [--limit N] [--batch B] [--max-new T] [--budget-hours H]
  python -m followup.erase.generate --model DIR --out OUT --replay      (no-edit readouts on the saved replies)

Each item is continued from its 2000-token prefix with the arm's hooks (followup.erase.hooks). Sampling is
temperature 1.0, top_p 0.95 (the original settings). Every arm uses the same seed for the same batch, so arms
differ only through the edit. Writes OUT/<split>_<arm>.jsonl (one row per item; resumable) and OUT/timing.jsonl.
Stops cleanly when --budget-hours of wall time is used up.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from followup.erase.hooks import ARMS, LoopHooks, edit_for, per_sequence_means, prefix_means, readouts_from
from followup.erase.prompts import CUT, Item, oneoff_items, original_items

DIRECTIONS = Path("analysis/followup/erase/directions.npz")
SEED = 20261907
TEMPERATURE, TOP_P = 1.0, 0.95
LOOPS = 4


def load_model(model_dir: str):
    from transformers import AutoTokenizer, DoryForCausalLM
    tok = AutoTokenizer.from_pretrained(model_dir)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = DoryForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    model.model.config.n_recurrent_loops = LOOPS
    return tok, model


def left_pad(seqs: list[tuple[int, ...]], pad: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, n - len(s):] = torch.tensor(s)
        mask[b, n - len(s):] = 1
    return ids.to(device), mask.to(device)


def stop_ids(tok, model) -> set[int]:
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    return {int(e) for e in eos if e is not None} | ({tok.eos_token_id} if tok.eos_token_id is not None else set())


@torch.no_grad()
def continue_batch(tok, model, items: list[Item], arm: str, directions: dict, max_new: int, seed: int) -> list[dict]:
    """Continue each item from its prefix with the arm's hooks; return one row per item."""
    device = model.device
    ids, mask = left_pad([it.input_ids for it in items], tok.pad_token_id or 0, device)
    reads = readouts_from(directions, LOOPS, device)
    stops = stop_ids(tok, model)
    torch.manual_seed(seed)
    t0 = time.time()
    with LoopHooks(model, edit_for(arm, directions, LOOPS, device), reads) as hk:
        out = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                             max_new_tokens=max_new, pad_token_id=tok.pad_token_id or 0, eos_token_id=sorted(stops))
    seconds = time.time() - t0
    new = out[:, ids.shape[1]:].tolist()
    rows, lengths = [], []
    for it, seq in zip(items, new):
        end = next((j + 1 for j, t in enumerate(seq) if t in stops), None)
        kept = seq[:end] if end else seq
        lengths.append(len(kept))
        rows.append({"key": it.key, "task_id": it.task_id, "split": it.split, "arm": arm,
                     "new_token_ids": kept, "finish": "stop" if end else "length"})
    pad = ids.shape[1]
    starts = [pad - len(it.input_ids) + it.prompt_len for it in items]
    pre = prefix_means(hk.steps[0], starts, [pad] * len(items))
    gen = per_sequence_means(hk.steps, lengths)
    for r, p, g in zip(rows, pre, gen):
        r.update({"readout_prefix": p, "readout_generated": g, "batch_seconds": seconds, "batch_size": len(items),
                  "seed": seed})
    return rows


@torch.no_grad()
def make_original_prefixes(tok, model, items: list[Item], directions: dict, batch: int, out: Path) -> list[Item]:
    """Unmodified tasks have no saved reply: generate CUT reasoning tokens with no edit (seeded), then branch."""
    path = out / "original_prefixes.jsonl"
    done = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())} if path.exists() else {}
    for b in range(0, len(items), batch):
        chunk = [it for it in items[b:b + batch] if it.key not in done]
        if not chunk:
            continue
        rows = continue_batch(tok, model, chunk, "none", directions, CUT, SEED + 10_000 + b)
        with path.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
                done[r["key"]] = r
    kept = []
    end_think = tok.convert_tokens_to_ids("</think>")
    for it in items:
        r = done[it.key]
        if r["finish"] == "length" and end_think not in r["new_token_ids"]:  # still reasoning at the cut
            kept.append(Item(it.key, it.task_id, it.split, it.input_ids + tuple(r["new_token_ids"]), it.prompt_len, ()))
    return kept


def run_arms(tok, model, items: list[Item], arms: list[str], directions: dict, batch: int, max_new: int, out: Path,
             deadline: float, split: str) -> bool:
    order = list(items)  # fixed batches in the given order, shared by every arm
    batches = [order[b:b + batch] for b in range(0, len(order), batch)]
    for arm in arms:
        path = out / f"{split}_{arm}.jsonl"
        done = {json.loads(x)["key"] for x in path.read_text().splitlines()} if path.exists() else set()
        for bi, chunk in enumerate(batches):
            if all(it.key in done for it in chunk):
                continue
            if time.time() > deadline:
                print("BUDGET_STOP", arm, bi, flush=True)
                return False
            rows = continue_batch(tok, model, chunk, arm, directions, max_new, SEED + bi)
            n_tok = sum(len(r["new_token_ids"]) for r in rows)
            with path.open("a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            with (out / "timing.jsonl").open("a") as f:
                slots = len(rows) * max(len(r["new_token_ids"]) for r in rows)
                f.write(json.dumps({"split": split, "arm": arm, "batch": bi, "size": len(rows), "new_tokens": n_tok,
                                    "slots": slots, "slots_per_s": slots / rows[0]["batch_seconds"],
                                    "seconds": rows[0]["batch_seconds"], "tok_per_s": n_tok / rows[0]["batch_seconds"]}) + "\n")
            print(f"{split} {arm} batch {bi + 1}/{len(batches)} {n_tok} tok {rows[0]['batch_seconds']:.0f}s", flush=True)
    return True


@torch.no_grad()
def replay(tok, model, items: list[Item], directions: dict, out: Path) -> None:
    """No-edit readouts over each saved continuation, by one teacher-forced forward pass (no sampling)."""
    path = out / "oneoff_saved_replay.jsonl"
    done = {json.loads(x)["key"] for x in path.read_text().splitlines()} if path.exists() else set()
    reads = readouts_from(directions, LOOPS, model.device)
    for it in items:
        if it.key in done:
            continue
        full = torch.tensor([list(it.input_ids) + list(it.saved_continuation)], device=model.device)
        with LoopHooks(model, None, reads) as hk:
            model.model(input_ids=full, use_cache=False)
        step = hk.steps[0]
        n0 = len(it.input_ids)
        row = {"key": it.key, "task_id": it.task_id, "arm": "saved",
               "readout_prefix": {k: float(v[0, it.prompt_len:n0].mean()) for k, v in step.items()},
               "readout_generated": {k: float(v[0, n0:].mean()) if full.shape[1] > n0 else None for k, v in step.items()}}
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--arms", default="all,random_all")
    p.add_argument("--split", choices=["oneoff", "original"], default="oneoff")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new", type=int, default=12000)
    p.add_argument("--budget-hours", type=float, default=1.0)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--first", type=int, default=0, help="run the first N replies of plan.ORDER (pilot: 16)")
    a = p.parse_args()
    arms = a.arms.split(",")
    if any(x not in ARMS for x in arms):
        raise SystemExit(f"arms must be in {ARMS}")
    a.out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.budget_hours * 3600
    with np.load(DIRECTIONS) as z:
        directions = {k: z[k] for k in z.files}
    tok, model = load_model(a.model)
    items = oneoff_items(LOOPS)
    if a.replay:
        replay(tok, model, items[a.offset:a.offset + a.limit] if a.limit else items, directions, a.out)
        return 0
    if a.split == "original":
        from followup.erase.plan import ORIGINAL_TASKS
        items = make_original_prefixes(tok, model, original_items(list(ORIGINAL_TASKS), a.model), directions, a.batch, a.out)
    if a.split == "oneoff":
        from followup.erase.plan import ORDER
        by_key = {it.key: it for it in items}
        items = [by_key[k] for k in ORDER[:a.first or len(ORDER)]]
    sel = items[a.offset:a.offset + a.limit] if a.limit else items[a.offset:]
    finished = run_arms(tok, model, sel, arms, directions, a.batch, a.max_new, a.out, deadline, a.split)
    print("DONE" if finished else "STOPPED_AT_BUDGET", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
