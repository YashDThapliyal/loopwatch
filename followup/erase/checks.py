"""Checks on the real weights before any erase-test generation (run first on the pod; exit 1 stops the run).

  python -m followup.erase.checks --model DIR --out OUT [--speed-batch 16 --speed-tokens 256]

1. no-edit hooks leave the logits unchanged (exactly);
2. each recurrent hook fires once per loop (4 calls per site per forward);
3. after the edit, the probe readout at rec_mid is about the same for every token (its spread falls below 1% of
   the no-edit spread; BF16 rounding of the edited state leaves about 0.1%) in the loops that are edited, and the
   loops before the first edit are untouched;
4. the saved tokens are likely under the model: mean log-prob beats the same tokens shuffled by >= 3 nats/token
   (the same check as data/probe/hook_checks.json);
5. measured generation speed with hooks: one batch of --speed-batch items for --speed-tokens new tokens, per arm.
Writes OUT/checks.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from followup.erase.generate import DIRECTIONS, continue_batch, load_model
from followup.erase.hooks import LoopHooks, edit_for, readouts_from
from followup.erase.prompts import Item, oneoff_items

MARGIN = 3.0
PIN_RATIO = 0.01  # readout spread after the edit / spread without it (BF16 rounding leaves about 0.001)
N_LOGPROB = 512


@torch.no_grad()
def logits(model, ids, edit=None, reads=None):
    with LoopHooks(model, edit, reads or {}) as hk:
        out = model(input_ids=ids, use_cache=False).logits.float()
    return out, hk


@torch.no_grad()
def margin(model, ids: torch.Tensor, start: int) -> dict:
    def mean_lp(x: torch.Tensor) -> float:
        lp = torch.log_softmax(model(input_ids=x, use_cache=False).logits.float()[0, start - 1:-1], -1)
        return float(lp.gather(-1, x[0, start:, None]).mean())
    cont = ids[0, start:].tolist()
    random.Random(0).shuffle(cont)
    shuffled = torch.cat([ids[:, :start], torch.tensor([cont], device=ids.device)], 1)
    a, b = mean_lp(ids), mean_lp(shuffled)
    return {"saved": a, "shuffled": b, "margin": a - b, "ok": a - b >= MARGIN}


def check_item(model, it, d: dict) -> dict:
    dev = model.device
    full = list(it.input_ids) + list(it.saved_continuation[:N_LOGPROB])
    ids = torch.tensor([full], device=dev)
    reads = readouts_from(d, 4, dev)
    ref, _ = logits(model, ids)
    same, hk = logits(model, ids, None, reads)
    base = hk.steps[-1]
    res = {"key": it.key, "tokens": len(full), "none_identical": bool(torch.equal(ref, same)),
           "calls": dict(hk.calls), "calls_ok": hk.calls == {"rec_mid": 4, "rec_end": 4}}
    for arm in ("loop1", "all", "random_all"):
        _, hk = logits(model, ids, edit_for(arm, d, 4, dev), reads)
        s = hk.steps[-1]
        spread = {k: float(v.float().std()) for k, v in s.items() if k.endswith("|after")}
        ratio = {k: v / float(base[k.removesuffix("|after")].float().std()) for k, v in spread.items()}
        res[arm] = {"after_readout_sd": spread, "sd_ratio_to_no_edit": ratio,
                    "loop1_mid_unchanged": bool(torch.equal(s["rec_mid@loop1"], base["rec_mid@loop1"])),
                    "loop2_mid_changed": bool(not torch.equal(s["rec_mid@loop2"], base["rec_mid@loop2"]))}
        if arm != "random_all":
            res[arm]["pinned"] = all(v < PIN_RATIO for v in ratio.values())
    res["logprob"] = margin(model, ids, len(it.input_ids))
    return res


def shorten(it: Item, n: int) -> Item:
    """Keep the prompt and the first n reasoning tokens; the next n saved tokens are scored in the log-prob check."""
    full = list(it.input_ids) + list(it.saved_continuation)
    cut = it.prompt_len + n
    return Item(it.key, it.task_id, it.split, tuple(full[:cut]), it.prompt_len, tuple(full[cut:cut + n]))


def speed(tok, model, items, d, batch: int, tokens: int) -> dict:
    out = {}
    for arm in ("none", "all"):
        t0 = time.time()
        rows = continue_batch(tok, model, items[:batch], arm, d, tokens, seed=1)
        n = sum(len(r["new_token_ids"]) for r in rows)
        out[arm] = {"batch": len(rows), "new_tokens": n, "seconds": time.time() - t0, "tok_per_s": n / (time.time() - t0)}
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--speed-batch", type=int, default=16)
    p.add_argument("--speed-tokens", type=int, default=256)
    p.add_argument("--short", type=int, default=0,
                   help="check on the prompt plus SHORT reasoning tokens only (for a small local machine)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with np.load(DIRECTIONS) as z:
        d = {k: z[k] for k in z.files}
    tok, model = load_model(a.model)
    items = sorted(oneoff_items(4), key=lambda it: len(it.input_ids))
    picked = items[:2]
    if a.short:
        picked = [shorten(it, a.short) for it in picked]
    checks = [check_item(model, it, d) for it in picked]
    ok = all(c["none_identical"] and c["calls_ok"] and c["logprob"]["ok"] and c["loop1"]["pinned"] and c["all"]["pinned"]
             and c["loop1"]["loop1_mid_unchanged"] and c["loop1"]["loop2_mid_changed"] for c in checks)
    res = {"device": str(model.device), "checks": checks, "all_ok": ok}
    if ok and a.speed_batch:
        res["speed"] = speed(tok, model, items, d, a.speed_batch, a.speed_tokens)
    (a.out / "checks.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"all_ok": ok, "speed": res.get("speed")}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
