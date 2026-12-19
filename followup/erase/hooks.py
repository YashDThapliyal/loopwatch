"""Hooks for the erase test: project a direction out at the recurrent middle layer during chosen loops,
and read the probe signal at the middle and end recurrent layers of every loop.

A forward hook on a recurrent layer fires once per loop per forward call; a pre-hook on the base model
resets the counter, so the call count is the loop index (as in probe.capture).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from probe.capture import site_layers

ARMS = ("none", "loop1", "loop4", "all", "random_all")


@dataclass(frozen=True)
class Edit:
    loops: frozenset[int]
    u: dict[int, torch.Tensor]  # loop -> unit direction (float32)
    m: dict[int, torch.Tensor]  # loop -> anchor point (float32)


def edit_for(arm: str, d: dict[str, np.ndarray], n_loops: int, device) -> Edit | None:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm == "none":
        return None
    loops = {"loop1": {1}, "loop4": {n_loops}, "all": set(range(1, n_loops + 1)),
             "random_all": set(range(1, n_loops + 1))}[arm]

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=device)

    u = {k: t(d["random_u"] if arm == "random_all" else d[f"edit_u_{k}"]) for k in loops}
    return Edit(frozenset(loops), u, {k: t(d[f"edit_m_{k}"]) for k in loops})


def project(h: torch.Tensor, u: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """h - ((h - m) . u) u, computed in float32 and cast back."""
    hf = h.float()
    return (hf - ((hf - m) @ u).unsqueeze(-1) * u).to(h.dtype)


@dataclass
class Readout:
    v: torch.Tensor  # w / sd
    b: float  # constant so that r(h) = h . v + b equals the probe score

    @staticmethod
    def from_arrays(mu, sd, centre, w, device) -> Readout:
        v = (w / sd).astype(np.float32)
        b = float(-(mu / sd) @ w - centre @ w)
        return Readout(torch.tensor(v, device=device), b)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        return h.float() @ self.v + self.b


def readouts_from(d: dict[str, np.ndarray], n_loops: int, device) -> dict[str, Readout]:
    out = {}
    for k in range(1, n_loops + 1):
        for site in ("rec_mid", "rec_end"):
            p = f"read_{site}_{k}_"
            out[f"{site}@loop{k}"] = Readout.from_arrays(d[p + "mu"], d[p + "sd"], d[p + "centre"], d[p + "w"], device)
    return out


@dataclass
class LoopHooks:
    """Attach with `with LoopHooks(model, edit, readouts) as hk:`; hk.steps holds one dict per forward call:
    name -> (batch, positions) readouts on CPU. "rec_mid@loopK" is read before the edit, "rec_mid@loopK|after"
    after it (only for edited loops)."""

    model: object
    edit: Edit | None
    readouts: dict[str, Readout]
    steps: list[dict[str, torch.Tensor]] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    _handles: list = field(default_factory=list)

    def __enter__(self) -> LoopHooks:
        base = self.model.model
        layers = site_layers(base.config)
        self._handles = [base.register_forward_pre_hook(self._reset),
                         base.layers[layers["rec_mid"]].register_forward_hook(self._hook("rec_mid")),
                         base.layers[layers["rec_end"]].register_forward_hook(self._hook("rec_end"))]
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _reset(self, module, args):
        self.calls = {}
        self.steps.append({})

    def _hook(self, site: str):
        def fn(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            k = self.calls.get(site, 0) + 1
            self.calls[site] = k
            name = f"{site}@loop{k}"
            step = self.steps[-1]
            if name in self.readouts:
                step[name] = self.readouts[name](h).detach().cpu()
            if site == "rec_mid" and self.edit is not None and k in self.edit.loops:
                h2 = project(h, self.edit.u[k], self.edit.m[k])
                if name in self.readouts:
                    step[name + "|after"] = self.readouts[name](h2).detach().cpu()
                return (h2, *output[1:]) if isinstance(output, tuple) else h2
            return None
        return fn


def per_sequence_means(steps: list[dict[str, torch.Tensor]], lengths: list[int]) -> list[dict[str, float]]:
    """Mean readout over each sequence's generated tokens. steps[0] is the prefill (skipped); each later step
    is one decode step with shape (batch, 1). lengths[b] = number of generated tokens kept for sequence b."""
    decode = steps[1:]
    names = sorted({n for s in decode for n in s})
    out = []
    for b, n in enumerate(lengths):
        row = {}
        for name in names:
            vals = [s[name][b, -1].item() for s in decode[: max(0, n - 1)] if name in s]
            row[name] = float(np.mean(vals)) if vals else None
        out.append(row)
    return out


def prefix_means(step: dict[str, torch.Tensor], starts: list[int], ends: list[int]) -> list[dict[str, float]]:
    """Mean readout over positions [start, end) of the prefill step, per sequence (left padding already in index)."""
    return [{name: float(t[b, s:e].mean()) for name, t in step.items()} for b, (s, e) in enumerate(zip(starts, ends))]
