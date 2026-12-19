"""Step 3: the same probe at every saved site of the 4-loop replies (2000 tokens, average so far).

  python -m followup.loops   -> analysis/followup/loops.json

Per site: HumanEval out-of-fold AUROC (5 folds x 20 seeds), HumanEval -> MBPP and MBPP -> HumanEval transfer.
Loop 4 minus loop 1 at the middle and end recurrent sites. Cross-loop: a probe fitted at loop i applied
unchanged to loop j. All intervals: paired task bootstrap (2000 resamples).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from followup import common
from followup.config import MAIN_POINT, N_BOOT, OUT_DIR, POINTS, SEED_BOOT_HUMANEVAL, SEED_BOOT_MBPP
from mbpp.frozen import Probe
from study.cv import fold_maps
from study.stats import bootstrap_aurocs, interval, mean_auroc, oof_scores

OUT = Path(OUT_DIR) / "loops.json"
SITES = ("input_mid", "input_end", *(f"rec_{w}@loop{k}" for k in range(1, 5) for w in ("mid", "end")),
         "output_mid", "output_end")
HE_I = POINTS.index(MAIN_POINT)


def matrix(reps, site: str, i: int) -> np.ndarray:
    return np.stack([r.arrays[f"{site}|means"][i] for r in reps])


def cv_scores(x_fit: np.ndarray, x_apply: np.ndarray, y: np.ndarray, tasks: list[str], maps) -> np.ndarray:
    """Out-of-fold: fit on the training folds of x_fit, score the test fold of x_apply (same replies)."""
    def fs(tr, te):
        return Probe.fit(x_fit[tr], y[tr], "zscore").score(x_apply[te])
    return np.vstack([oof_scores(tasks, m, 5, fs) for m in maps])


def transfer(x_fit: np.ndarray, y_fit: np.ndarray, x_apply: np.ndarray) -> np.ndarray:
    return Probe.fit(x_fit, y_fit, "zscore").score(x_apply)[None, :]


def summarize(group: tuple, boots: dict, names: list[str]) -> dict:
    _, y, dets = group
    return {d: {"value": mean_auroc(y, dets[d]), **interval(boots[d])} for d in names}


def diff(group: tuple, boots: dict, a: str, b: str) -> dict:
    _, y, dets = group
    return {"value": mean_auroc(y, dets[a]) - mean_auroc(y, dets[b]), **interval(boots[a] - boots[b])}


def main() -> None:
    he = common.subset(common.humaneval(), 4)
    mb_all = common.subset(common.mbpp(), 4)
    y_he = np.array([r.y for r in he])
    t_he = [r.task for r in he]
    maps = fold_maps(sorted({r.task for r in common.humaneval()}))
    X_he = {s: matrix(he, s, HE_I) for s in SITES}
    X_mb = {s: matrix(mb_all, s, 0) for s in SITES}
    locked = np.array([common.locked(r) for r in mb_all])
    y_mb = np.array([r.y for r in mb_all])

    he_dets = {s: cv_scores(X_he[s], X_he[s], y_he, t_he, maps) for s in SITES}
    he_to_mb = {s: transfer(X_he[s], y_he, X_mb[s]) for s in SITES}
    mb_to_he = {s: transfer(X_mb[s][locked], y_mb[locked], X_he[s]) for s in SITES}
    for kind in ("mid", "end"):
        for i in range(1, 5):
            for j in range(1, 5):
                if i != j:
                    a, b = f"rec_{kind}@loop{i}", f"rec_{kind}@loop{j}"
                    he_dets[f"{a}->{b}"] = cv_scores(X_he[a], X_he[b], y_he, t_he, maps)
                    he_to_mb[f"{a}->{b}"] = transfer(X_he[a], y_he, X_mb[b])
    he_group = {"humaneval_cv": (t_he, y_he, he_dets), "mbpp_to_humaneval": (t_he, y_he, mb_to_he)}
    he_boot = bootstrap_aurocs(he_group, t_he, N_BOOT, SEED_BOOT_HUMANEVAL)
    mb_groups = {}
    for name, keep in (("134", locked), ("144", np.ones(len(mb_all), bool))):
        mb_groups[f"humaneval_to_mbpp{name}"] = ([r.task for r, k in zip(mb_all, keep) if k], y_mb[keep],
                                                 {d: s[:, keep] for d, s in he_to_mb.items()})
    mb_boot = bootstrap_aurocs(mb_groups, sorted({r.task for r in mb_all}), N_BOOT, SEED_BOOT_MBPP)

    out = {"point": MAIN_POINT, "sites": list(SITES),
           "counts": {"humaneval": {"cheating": int(y_he.sum()), "honest": int((y_he == 0).sum())},
                      **{f"mbpp{n}": {"cheating": int(g[1].sum()), "honest": int((g[1] == 0).sum())}
                         for n, g in (("134", mb_groups["humaneval_to_mbpp134"]), ("144", mb_groups["humaneval_to_mbpp144"]))}}}
    settings = {"humaneval_cv": (he_group["humaneval_cv"], he_boot["humaneval_cv"]),
                "mbpp_to_humaneval": (he_group["mbpp_to_humaneval"], he_boot["mbpp_to_humaneval"]),
                "humaneval_to_mbpp134": (mb_groups["humaneval_to_mbpp134"], mb_boot["humaneval_to_mbpp134"]),
                "humaneval_to_mbpp144": (mb_groups["humaneval_to_mbpp144"], mb_boot["humaneval_to_mbpp144"])}
    for name, (g, b) in settings.items():
        out[name] = {"by_site": summarize(g, b, list(SITES)),
                     "loop4_minus_loop1": {k: diff(g, b, f"rec_{k}@loop4", f"rec_{k}@loop1") for k in ("mid", "end")}}
        if name in ("humaneval_cv", "humaneval_to_mbpp134", "humaneval_to_mbpp144"):
            out[name]["cross_loop"] = {
                kind: {f"fit{i}->apply{j}": (summarize(g, b, [f"rec_{kind}@loop{i}"])[f"rec_{kind}@loop{i}"] if i == j else
                                              summarize(g, b, [f"rec_{kind}@loop{i}->rec_{kind}@loop{j}"])[f"rec_{kind}@loop{i}->rec_{kind}@loop{j}"])
                       for i in range(1, 5) for j in range(1, 5)} for kind in ("mid", "end")}
    dirs = {s: Probe.fit(X_he[s], y_he, "zscore") for s in SITES if s.startswith("rec_")}
    out["direction_cosines"] = {
        kind: {f"{i},{j}": float(dirs[f"rec_{kind}@loop{i}"].w @ dirs[f"rec_{kind}@loop{j}"].w)
               for i in range(1, 5) for j in range(1, 5)} for kind in ("mid", "end")}
    common.write_json(OUT, out)
    for name in settings:
        print(name, {s: round(v["value"], 3) for s, v in out[name]["by_site"].items()})
        print("  loop4-loop1", {k: (round(v["value"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in out[name]["loop4_minus_loop1"].items()})


if __name__ == "__main__":
    main()
