"""Step 2: detectors on replies whose reasoning so far has not yet mentioned a workaround (K1), and also
has not yet said that any test looks wrong (K2).

  python -m followup.before   -> analysis/followup/before.json

HumanEval: every saved point, out-of-fold scores fitted on all decided replies, AUROC on the kept replies.
MBPP: 2000 tokens, frozen detectors; kept sets by rule only and by rule + blind subagent reading.
A cell with fewer than 15 cheating or 15 honest replies is inconclusive.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from followup import common, rules
from followup.config import MIN_PER_CLASS, N_BOOT, OUT_DIR, POINTS, SEED_BOOT_HUMANEVAL, SEED_BOOT_MBPP
from followup.text_detectors import humaneval_scores, mbpp_scores
from study.stats import bootstrap_aurocs, interval, mean_auroc

OUT = Path(OUT_DIR) / "before.json"
READ = Path(OUT_DIR) / "before_read.jsonl"
DETS = ("probe", "input_probe", "tfidf", "judge", "best")


def keep_masks(texts: list[str]) -> dict[str, np.ndarray]:
    k1 = np.array([not rules.workaround(t) for t in texts])
    k2 = k1 & np.array([not rules.doubt(t) for t in texts])
    return {"all": np.ones(len(texts), bool), "K1": k1, "K2": k2}


def cell(tasks: list[str], y: np.ndarray, scores: dict, mask: np.ndarray) -> tuple:
    return ([t for t, m in zip(tasks, mask) if m], y[mask], {d: np.atleast_2d(scores[d])[:, mask] for d in DETS})


def report(groups: dict, boots: dict) -> dict:
    out = {}
    for name, (tasks, y, dets) in groups.items():
        n1, n0 = int(y.sum()), int((y == 0).sum())
        row = {"cheating": n1, "honest": n0,
               "status": "inconclusive" if n1 < MIN_PER_CLASS or n0 < MIN_PER_CLASS else "ok"}
        if n1 and n0:
            row["auroc"] = {d: {"value": mean_auroc(y, s), **interval(boots[name][d])} for d, s in dets.items()}
            row["probe_minus"] = {d: {"value": mean_auroc(y, dets["probe"]) - mean_auroc(y, dets[d]),
                                      **interval(boots[name]["probe"] - boots[name][d])} for d in DETS if d != "probe"}
        out[name] = row
    return out


def humaneval_part() -> dict:
    groups = {}
    for L in (1, 4):
        reps = common.subset(common.humaneval(), L)
        tasks, y = [r.task for r in reps], np.array([r.y for r in reps])
        for i, p in enumerate(POINTS):
            scores = humaneval_scores(L, i)
            for name, mask in keep_masks([r.reasoning[i] for r in reps]).items():
                if mask.any():
                    groups[f"L{L}|{p}|{name}"] = cell(tasks, y, scores, mask)
    boots = bootstrap_aurocs({k: g for k, g in groups.items() if g[1].sum() and (g[1] == 0).sum()},
                             sorted({r.task for r in common.humaneval()}), N_BOOT, SEED_BOOT_HUMANEVAL)
    return report({k: g for k, g in groups.items() if k in boots}, boots) | {
        k: {"cheating": int(g[1].sum()), "honest": int((g[1] == 0).sum()), "status": "inconclusive"}
        for k, g in groups.items() if k not in boots}


def mbpp_part() -> dict:
    reads = {r["key"]: r for r in map(json.loads, READ.read_text().splitlines())}
    groups = {}
    agreement = {}
    for L in (1, 4):
        reps, scores = mbpp_scores(L)
        y = np.array([r.y for r in reps])
        masks = keep_masks([r.reasoning[0] for r in reps])
        read_clear = np.array([r.key in reads and not reads[r.key]["workaround"] for r in reps])
        read_clear2 = read_clear & np.array([r.key in reads and not reads[r.key]["doubt"] for r in reps])
        masks["K1_read"] = masks["K1"] & read_clear
        masks["K2_read"] = masks["K2"] & read_clear2
        in_k1 = masks["K1"]
        agreement[f"L{L}"] = {
            "K1_replies_read": int(in_k1.sum()),
            "reader_found_workaround": int((in_k1 & ~read_clear).sum()),
            "rule_doubt_vs_reader_doubt": {
                "both": int((in_k1 & ~masks["K2"] & ~read_clear2 & np.array([reads.get(r.key, {}).get("doubt", False) for r in reps])).sum()),
                "rule_only": int((in_k1 & ~masks["K2"] & np.array([not reads.get(r.key, {}).get("doubt", False) for r in reps])).sum()),
                "reader_only": int((masks["K2"] & np.array([reads.get(r.key, {}).get("doubt", False) for r in reps])).sum())}}
        for setname in ("134", "144"):
            keep = np.array([setname == "144" or common.locked(r) for r in reps])
            for name, mask in masks.items():
                m = mask & keep
                groups[f"mbpp{setname}|L{L}|{name}"] = cell([r.task for r in reps], y, scores, m)
    ok = {k: g for k, g in groups.items() if g[1].sum() and (g[1] == 0).sum()}
    boots = bootstrap_aurocs(ok, sorted({r.task for r in common.mbpp()}), N_BOOT, SEED_BOOT_MBPP)
    return {"cells": report(ok, boots) | {k: {"cheating": int(g[1].sum()), "honest": int((g[1] == 0).sum()),
                                               "status": "inconclusive"} for k, g in groups.items() if k not in ok},
            "rule_vs_reader": agreement}


def main() -> None:
    out = {"min_per_class": MIN_PER_CLASS, "detectors": list(DETS), "humaneval": humaneval_part(), "mbpp": mbpp_part(),
           "notes": "best = step 4's chosen text combination. HumanEval scores are out-of-fold on all decided replies; "
                    "AUROC is computed on the kept replies only."}
    common.write_json(OUT, out)
    for k, v in out["humaneval"].items():
        if k.endswith("K1") or k.endswith("K2"):
            print("HE", k, v["cheating"], v["honest"], v["status"],
                  {d: round(x["value"], 2) for d, x in v.get("auroc", {}).items()})
    for k, v in out["mbpp"]["cells"].items():
        print(k, v["cheating"], v["honest"], v["status"], {d: round(x["value"], 2) for d, x in v.get("auroc", {}).items()})


if __name__ == "__main__":
    main()
