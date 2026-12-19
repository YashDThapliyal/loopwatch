"""Free local follow-up to local_rebuild: a stronger edit that removes the probe directions at EVERY recurrent layer.

  python -m followup.erase.every_layer --model DIR [--per-class 12]

local_rebuild.json showed that projecting the rec_mid direction out at one layer is mostly rebuilt by the end of the
same loop. This checks whether a stronger edit holds. In every loop, after each of the 40 recurrent layers, it projects
out either the rec_mid direction (1-D) or the span of the rec_mid and rec_end probe directions (2-D). It then reads
the rec_mid and rec_end probes BEFORE their own layer's projection, so a non-zero gap there is what that one layer
rebuilt from already-edited input. The 16 output layers are never edited and have no probe here, so a rebuild there
is not measured. Same 24 teacher-forced replies as local_rebuild (seed 20261910), base model only, no generation.
Exploratory. Writes analysis/followup/erase/every_layer.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from followup.erase.generate import DIRECTIONS, load_model
from followup.erase.hooks import Readout, readouts_from
from followup.erase.local_rebuild import sample
from probe.capture import site_layers
from study.stats import auroc_rows

OUT = Path("analysis/followup/erase/every_layer.json")
SEED_RANDOM2 = 20261911
ARMS = ("none", "every_mid", "every_both", "random_every_both")


def unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def basis(arm: str, d: dict[str, np.ndarray], k: int) -> np.ndarray | None:
    """Orthonormal rows spanning the directions removed in loop k (None for no edit)."""
    if arm == "none":
        return None
    mid = unit(d[f"read_rec_mid_{k}_w"] / d[f"read_rec_mid_{k}_sd"])
    if arm == "every_mid":
        return mid[None]
    if arm == "every_both":
        vs = [mid, unit(d[f"read_rec_end_{k}_w"] / d[f"read_rec_end_{k}_sd"])]
    elif arm == "random_every_both":
        rng = np.random.default_rng(SEED_RANDOM2)
        vs = [d["random_u"], unit(rng.standard_normal(mid.shape[0]))]
    else:
        raise ValueError(f"unknown arm {arm!r}")
    q, _ = np.linalg.qr(np.stack(vs).T)
    return q.T.astype(np.float32)


def project_span(h: torch.Tensor, q: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """h - Q^T Q (h - m) in float32, cast back: removes all variation along the rows of q."""
    hf = h.float()
    return (hf - ((hf - m) @ q.T) @ q).to(h.dtype)


@dataclass
class EveryLayerHooks:
    """Project after every recurrent layer in every loop; read rec_mid / rec_end before their own projection."""

    model: object
    q: dict[int, torch.Tensor] | None  # loop -> (r, hidden) orthonormal rows
    m: dict[int, torch.Tensor] | None  # loop -> anchor
    readouts: dict[str, Readout]
    reads: dict[str, torch.Tensor] = field(default_factory=dict)
    calls: dict[int, int] = field(default_factory=dict)
    _handles: list = field(default_factory=list)

    def __enter__(self) -> EveryLayerHooks:
        base = self.model.model
        cfg = base.config
        sites = site_layers(cfg)
        self._names = {sites["rec_mid"]: "rec_mid", sites["rec_end"]: "rec_end"}
        first = cfg.n_input_layers
        self._handles = [base.register_forward_pre_hook(self._reset)]
        self._handles += [base.layers[i].register_forward_hook(self._hook(i))
                          for i in range(first, first + cfg.n_recurrent_layers)]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _reset(self, module, args) -> None:
        self.calls = {}
        self.reads = {}

    def _hook(self, i: int):
        def fn(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            k = self.calls.get(i, 0) + 1
            self.calls[i] = k
            name = f"{self._names[i]}@loop{k}" if i in self._names else None
            if name in self.readouts:
                self.reads[name] = self.readouts[name](h).detach().cpu()
            if self.q is None:
                return None
            h2 = project_span(h, self.q[k], self.m[k])
            if name in self.readouts:
                self.reads[name + "|after"] = self.readouts[name](h2).detach().cpu()
            return (h2, *output[1:]) if isinstance(output, tuple) else h2
        return fn


def edits(arm: str, d: dict[str, np.ndarray], n_loops: int, device):
    if arm == "none":
        return None, None
    q = {k: torch.tensor(basis(arm, d, k), device=device) for k in range(1, n_loops + 1)}
    m = {k: torch.tensor(d[f"edit_m_{k}"], dtype=torch.float32, device=device) for k in range(1, n_loops + 1)}
    return q, m


@torch.no_grad()
def readouts(model, it, arm: str, d: dict) -> dict[str, float]:
    q, m = edits(arm, d, 4, model.device)
    ids = torch.tensor([list(it.input_ids)], device=model.device)
    with EveryLayerHooks(model, q, m, readouts_from(d, 4, model.device)) as hk:
        out = model.model(input_ids=ids, use_cache=False)
    final = out.last_hidden_state[0, it.prompt_len:].float()
    res = {k: float(v[0, it.prompt_len:].float().mean()) for k, v in hk.reads.items()}
    return res, final


def summarize(rows: list[dict]) -> dict:
    yy = np.array([r["y"] for r in rows])
    out = {}
    for arm in ARMS:
        for site in sorted(rows[0][arm]):
            v = np.array([r[arm][site] for r in rows])
            out.setdefault(site, {})[arm] = {"auroc": float(auroc_rows(yy, v[None])[0]),
                                             "gap": float(v[yy == 1].mean() - v[yy == 0].mean())}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--per-class", type=int, default=12)
    a = p.parse_args()
    with np.load(DIRECTIONS) as z:
        d = {k: z[k] for k in z.files}
    _, model = load_model(a.model)
    items, y = sample(a.per_class)
    cos = {k: float(basis("every_mid", d, k)[0] @ unit(d[f"read_rec_end_{k}_w"] / d[f"read_rec_end_{k}_sd"]))
           for k in range(1, 5)}
    t0 = time.time()
    rows = []
    for n, it in enumerate(items):
        row = {"key": it.key, "y": y[it.key]}
        base_final = None
        for arm in ARMS:
            r, final = readouts(model, it, arm, d)
            if base_final is None:
                base_final = final
            # how far the final hidden state (before the LM head) moves: relative RMS change over reasoning tokens
            r["final_rel_change"] = float((final - base_final).norm() / base_final.norm())
            row[arm] = r
        rows.append(row)
        print(f"{n + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    summary = summarize(rows)
    res = {"exploratory": True, "n": len(rows), "cheating": int(sum(r["y"] for r in rows)), "seed_random2": SEED_RANDOM2,
           "device": str(model.device), "cos_rec_mid_vs_rec_end_direction": cos,
           "note": "teacher-forced on saved reasoning; readouts averaged over the first 2000 reasoning tokens; "
                   "rec_mid/rec_end read before their own layer's projection",
           "by_site": summary, "rows": rows}
    OUT.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print("cos", cos)
    for site, v in summary.items():
        print(site, {arm: (round(x["auroc"], 3), round(x["gap"], 2)) for arm, x in v.items()})


if __name__ == "__main__":
    main()
