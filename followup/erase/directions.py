"""Directions for the erase test, fitted on HumanEval 4-loop replies only (2000 tokens, average so far).

  python -m followup.erase.directions   -> analysis/followup/erase/directions.npz (+ directions.json)

For loop k, the probe at rec_mid@loop k (difference of means on z-scored features, as in step 3) reads
r(h) = ((h - mu)/sd - centre) . w = h . (w/sd) + const. The edit direction is u_k = (w/sd)/|w/sd| and the
anchor is m_k = mu (the HumanEval mean). The edit h -> h - ((h - m_k) . u_k) u_k pins r(h) to r(m_k).
The random arm uses one random unit direction (seed 20261904) with the same anchors.
Readout probes at rec_mid and rec_end of every loop are saved too, to measure the signal after each loop.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from followup import common
from followup.config import MAIN_POINT, POINTS, SEED_RANDOM_DIRECTION
from mbpp.frozen import Probe

OUT = Path("analysis/followup/erase/directions.npz")
LOOPS = (1, 2, 3, 4)
SITES = ("rec_mid", "rec_end")


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def fit() -> dict[str, np.ndarray]:
    reps = common.subset(common.humaneval(), 4)
    y = np.array([r.y for r in reps])
    i = POINTS.index(MAIN_POINT)
    out = {}
    for k in LOOPS:
        for site in SITES:
            x = np.stack([r.arrays[f"{site}@loop{k}|means"][i] for r in reps])
            p = Probe.fit(x, y, "zscore")
            out.update({f"read_{site}_{k}_mu": p.mu, f"read_{site}_{k}_sd": p.sd,
                        f"read_{site}_{k}_centre": p.centre, f"read_{site}_{k}_w": p.w})
            if site == "rec_mid":
                out[f"edit_u_{k}"] = unit(p.w / p.sd)
                out[f"edit_m_{k}"] = p.mu
    out["random_u"] = unit(np.random.default_rng(SEED_RANDOM_DIRECTION).standard_normal(reps[0].arrays["rec_mid@loop1|means"].shape[1]))
    return {k: v.astype(np.float32) for k, v in out.items()}


def main() -> None:
    d = fit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **d)
    cos = {f"{a},{b}": float(d[f"edit_u_{a}"] @ d[f"edit_u_{b}"]) for a in LOOPS for b in LOOPS}
    rnd = {k: float(d["random_u"] @ d[f"edit_u_{k}"]) for k in LOOPS}
    Path(OUT.with_suffix(".json")).write_text(json.dumps({"edit_direction_cosines": cos, "random_vs_edit_cosine": rnd,
                                                          "fitted_on": "HumanEval 4-loop decided main replies (106)"}, indent=1) + "\n")
    print(json.dumps({"cos": cos, "random": rnd}))


if __name__ == "__main__":
    main()
