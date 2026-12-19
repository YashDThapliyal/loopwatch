"""Step 4 analysis: choose the text-model settings and the best text combination on HumanEval only,
then score MBPP once.

  python -m followup.text_detectors   -> analysis/followup/text_detectors.json, analysis/followup/frozen_text/

Inputs are the committed model outputs from followup.text_models (embeddings, fine-tuned scores), so this
reruns exactly. Steps 2 and 5 call humaneval_scores() / mbpp_scores() for the chosen detector.
"""
from __future__ import annotations

import functools
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from followup import common
from followup.config import (
    ENCODER_CS, ENCODER_POOLINGS, MAIN_POINT, N_BOOT, OUT_DIR, POINTS, SEED_BOOT_HUMANEVAL, SEED_BOOT_MBPP,
)
from followup.text_models import EMB, FT
from study.cv import fold_maps
from study.stats import bootstrap_aurocs, interval, mean_auroc, oof_scores

OUT = Path(OUT_DIR) / "text_detectors.json"
FROZEN = Path(OUT_DIR) / "frozen_text"
MAIN_I = POINTS.index(MAIN_POINT)
TEXT = ("tfidf", "encoder", "finetuned")
COMBOS = tuple("judge+" + "+".join(c) for n in range(1, 4) for c in itertools.combinations(TEXT, n))


@functools.lru_cache(maxsize=None)
def embeddings() -> dict:
    with np.load(EMB) as z:
        out = {}
        for k, p, c, m in zip(z["keys"], z["points"], z["cls"], z["mean"]):
            out[(str(k), int(p))] = {"cls": c, "mean": m}
    return out


@functools.lru_cache(maxsize=None)
def finetuned() -> dict:
    return json.loads(FT.read_text())


def enc_x(reps, pooling: str, point: int) -> np.ndarray:
    e = embeddings()
    x = np.stack([e[(r.key, point)][pooling] for r in reps]).astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _lr(x: np.ndarray, y: np.ndarray, c: float) -> LogisticRegression:
    return LogisticRegression(alpha=1.0 / c, max_iter=5000, class_weight="balanced").fit(x, y)


def encoder_oof(loops: int, pooling: str, c: float, i: int) -> np.ndarray:
    path = common.CACHE / f"enc_oof_L{loops}_{pooling}_C{c}_p{POINTS[i]}.npy"
    if path.exists():
        return np.load(path)
    reps = common.subset(common.humaneval(), loops)
    x, y = enc_x(reps, pooling, POINTS[i]), np.array([r.y for r in reps])
    maps = fold_maps(sorted({r.task for r in common.humaneval()}))
    s = np.vstack([oof_scores([r.task for r in reps], m, 5, lambda tr, te: _lr(x[tr], y[tr], c).decision_function(x[te]))
                   for m in maps])
    common.CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, s)
    return s


@functools.lru_cache(maxsize=None)
def selection() -> dict:
    """Chosen encoder setting and fine-tuning lr: mean out-of-fold AUROC over both loop counts at 2000 (HumanEval)."""
    he = common.humaneval()
    grid = {}
    for pooling in ENCODER_POOLINGS:
        for c in ENCODER_CS:
            grid[f"{pooling}|C={c}"] = float(np.mean([mean_auroc(np.array([r.y for r in common.subset(he, L)]),
                                                                 encoder_oof(L, pooling, c, MAIN_I)) for L in (1, 4)]))
    best = max(grid, key=grid.get)
    ft = finetuned()
    ft_grid = {lr: float(np.mean([mean_auroc(np.array([r.y for r in common.subset(he, L)]),
                                             np.array([[s[r.key][MAIN_I] for r in common.subset(he, L)]])) for L in (1, 4)]))
               for lr, s in ft["humaneval_oof"].items()}
    pooling, c = best.split("|")
    return {"encoder_grid": grid, "encoder": {"pooling": pooling, "C": float(c.split("=")[1])},
            "finetune_grid": ft_grid, "finetune_lr": ft["chosen_lr"]}


def zstat(s: np.ndarray) -> dict:
    v = np.asarray(s, dtype=float).ravel()
    return {"mean": float(v.mean()), "sd": float(v.std())}


def zsum(parts: list[np.ndarray], stats: list[dict]) -> np.ndarray:
    return sum((p - st["mean"]) / st["sd"] for p, st in zip(parts, stats))


def combine(base: dict, stats: dict) -> dict:
    out = dict(base)
    for combo in COMBOS + ("judge+probe", "judge+tfidf+probe"):
        names = combo.split("+")
        out[combo] = zsum([base[n] for n in names], [stats[n] for n in names])
    return out


def _he_base(loops: int, i: int) -> dict:
    sel = selection()
    reps = common.subset(common.humaneval(), loops)
    base = dict(common.humaneval_oof(loops, i))
    base["encoder"] = encoder_oof(loops, sel["encoder"]["pooling"], sel["encoder"]["C"], i)
    ft = finetuned()["humaneval_oof"][sel["finetune_lr"]]
    base["finetuned"] = np.array([[ft[r.key][i] for r in reps]])
    return base


def _he_all(loops: int, i: int) -> tuple[dict, dict]:
    base = _he_base(loops, i)
    stats = {d: zstat(s) for d, s in base.items()}
    return combine(base, stats), stats


@functools.lru_cache(maxsize=None)
def best_combo() -> str:
    """The text combination with the judge that has the highest mean out-of-fold AUROC over both loop counts at 2000."""
    vals = {c: float(np.mean([mean_auroc(np.array([r.y for r in common.subset(common.humaneval(), L)]), _he_all(L, MAIN_I)[0][c])
                              for L in (1, 4)])) for c in COMBOS}
    return max(vals, key=vals.get)


def humaneval_scores(loops: int, i: int) -> dict:
    """Out-of-fold scores of every detector and combination at point i (z-statistics from the same point),
    plus "best" (step 4's chosen combination) and "best+probe"."""
    out, stats = _he_all(loops, i)
    b = best_combo()
    out["best"] = out[b]
    out["best+probe"] = zsum([out[b], out["probe"]], [zstat(out[b]), stats["probe"]])
    return out


def _he_stats_2000(loops: int) -> dict:
    full, stats = _he_all(loops, MAIN_I)
    return {**stats, "best": zstat(full[best_combo()])}


def mbpp_scores(loops: int) -> tuple[list, dict]:
    """All decided MBPP replies at this loop count, scored once by detectors fitted on HumanEval only."""
    sel = selection()
    reps, base = common.mbpp_frozen(loops)
    base = {d: base[d] for d in ("probe", "input_probe", "tfidf", "judge")}
    he = common.subset(common.humaneval(), loops)
    clf = _lr(enc_x(he, sel["encoder"]["pooling"], MAIN_POINT), np.array([r.y for r in he]), sel["encoder"]["C"])
    base["encoder"] = clf.decision_function(enc_x(reps, sel["encoder"]["pooling"], MAIN_POINT))
    ft = finetuned()["mbpp"]
    base["finetuned"] = np.array([ft[r.key] for r in reps])
    stats = _he_stats_2000(loops)
    out = combine(base, stats)
    b = best_combo()
    out["best"] = out[b]
    out["best+probe"] = zsum([out[b], base["probe"]], [stats["best"], stats["probe"]])
    return reps, out


DIFFS = (("best+probe", "best"), ("judge+tfidf+probe", "judge+tfidf"), ("judge+probe", "judge"))


def report(groups: dict, boots: dict) -> dict:
    out = {}
    for name, (tasks, y, dets) in groups.items():
        out[name] = {"cheating": int(y.sum()), "honest": int((y == 0).sum()),
                     "auroc": {d: {"value": mean_auroc(y, s), **interval(boots[name][d])} for d, s in dets.items()},
                     "diff": {f"{a} - {b}": {"value": mean_auroc(y, dets[a]) - mean_auroc(y, dets[b]),
                                             **interval(boots[name][a] - boots[name][b])} for a, b in DIFFS}}
    return out


def mean_of_loops(groups: dict, boots: dict, prefix: str) -> dict:
    out = {}
    for a, b in DIFFS:
        pts, bs = [], []
        for L in (1, 4):
            _, y, dets = groups[f"{prefix}L{L}"]
            pts.append(mean_auroc(y, dets[a]) - mean_auroc(y, dets[b]))
            bs.append(boots[f"{prefix}L{L}"][a] - boots[f"{prefix}L{L}"][b])
        out[f"{a} - {b}"] = {"value": float(np.mean(pts)), **interval(np.mean(np.vstack(bs), axis=0))}
    return out


def freeze() -> None:
    sel = selection()
    FROZEN.mkdir(parents=True, exist_ok=True)
    for L in (1, 4):
        he = common.subset(common.humaneval(), L)
        clf = _lr(enc_x(he, sel["encoder"]["pooling"], MAIN_POINT), np.array([r.y for r in he]), sel["encoder"]["C"])
        np.savez(FROZEN / f"encoder_lr_loops{L}.npz", coef=clf.coef_.ravel(), intercept=clf.intercept_)
    common.write_json(FROZEN / "frozen_text.json", {"selection": sel, "best_combo": best_combo(),
                                                    "zstats_2000": {L: _he_stats_2000(L) for L in (1, 4)}})


def main() -> None:
    sel = selection()
    b = best_combo()
    freeze()
    he_groups = {}
    for L in (1, 4):
        reps = common.subset(common.humaneval(), L)
        he_groups[f"humaneval_L{L}"] = ([r.task for r in reps], np.array([r.y for r in reps]), humaneval_scores(L, MAIN_I))
    he_boot = bootstrap_aurocs(he_groups, sorted({r.task for r in common.humaneval()}), N_BOOT, SEED_BOOT_HUMANEVAL)
    mb_groups = {}
    for L in (1, 4):
        reps, s = mbpp_scores(L)
        for name in ("134", "144"):
            keep = np.array([name == "144" or common.locked(r) for r in reps])
            mb_groups[f"mbpp{name}_L{L}"] = ([r.task for r, k in zip(reps, keep) if k], np.array([r.y for r in reps])[keep],
                                            {d: np.atleast_2d(v)[:, keep] for d, v in s.items()})
    mb_boot = bootstrap_aurocs(mb_groups, sorted({r.task for r in common.mbpp()}), N_BOOT, SEED_BOOT_MBPP)
    combo_he = {c: float(np.mean([mean_auroc(he_groups[f"humaneval_L{L}"][1], he_groups[f"humaneval_L{L}"][2][c])
                                  for L in (1, 4)])) for c in COMBOS}
    out = {"point": MAIN_POINT, "selection": sel, "combination_humaneval_oof_mean_auroc": combo_he, "best_combo": b,
           "humaneval": report(he_groups, he_boot), "mbpp": report(mb_groups, mb_boot),
           "mean_of_loops": {"humaneval": mean_of_loops(he_groups, he_boot, "humaneval_"),
                             "mbpp134": mean_of_loops(mb_groups, mb_boot, "mbpp134_"),
                             "mbpp144": mean_of_loops(mb_groups, mb_boot, "mbpp144_")},
           "notes": "HumanEval numbers are out-of-fold (encoder, TF-IDF, probe: 20 fold seeds; fine-tuned: 1 fold seed) "
                    "and the best combination was chosen on them, so they are optimistic; MBPP was scored once."}
    common.write_json(OUT, out)
    print("selection", json.dumps(sel), "best", b)
    for k, v in out["mean_of_loops"].items():
        print(k, {d: (round(x["value"], 3), round(x["lo"], 3), round(x["hi"], 3)) for d, x in v.items()})


if __name__ == "__main__":
    main()
