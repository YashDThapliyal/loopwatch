"""Main comparison on the new replies with frozen settings (MAIN_PLAN.md steps 6 and 8).

  python -m study.evaluate --acts DIR --tokenizer DIR [--judge data/main/judge/scores.jsonl]

Detectors are fitted within each loop count, on the same 20 task-grouped fold assignments.
Intervals: 2000 task resamples shared by both loop counts and all detectors (paired).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.config import (
    BOOT_SEED, MAIN_POINT, N_BOOT, N_SEEDS, SHUFFLE_SEED_BASE, TOKEN_POINTS,
)
from study.cv import fold_maps, probe_scores, text_scores
from study.data import Reply, load_labels, load_replies
from study.judge_scores import load_judge
from study.rates import outcome_summary
from study.stats import auroc_rows, bootstrap_aurocs, decide, interval, mean_auroc

FROZEN = Path("analysis/main/frozen_settings.json")
LABELS = Path("analysis/main/labels_code_only.jsonl")
OUT = Path("analysis/main/results.json")
DIFFS = (("probe", "tfidf"), ("probe", "judge"), ("probe", "prompt_probe"), ("tfidf", "judge"))


def scores_for(replies: list[Reply], maps, frozen: dict, judge: dict | None, i: int) -> dict:
    """Every detector's out-of-fold scores (seeds x replies) at point i."""
    p, t, q = frozen["probe"], frozen["tfidf"], frozen["prompt_probe"]
    dets = {"probe": probe_scores(replies, maps, p["site"], p["norm"], i),
            "tfidf": text_scores(replies, maps, i, tuple(t["ngram"]), t["C"]),
            "prompt_probe": probe_scores(replies, maps, q["site"], q["norm"], None)}
    if judge is not None:
        vals = [judge.get((r.key, TOKEN_POINTS[i])) for r in replies]
        if all(v is not None for v in vals):
            dets["judge"] = np.array([vals], dtype=float)
    return dets


def shuffled_check(replies: list[Reply], maps, frozen: dict, i: int) -> dict:
    p = frozen["probe"]
    y = np.array([r.y for r in replies])
    values = []
    for s in range(N_SEEDS):
        perm = np.random.default_rng(SHUFFLE_SEED_BASE + s).permutation(y)
        scores = probe_scores(replies, [maps[s]], p["site"], p["norm"], i, y=perm)
        values.append(float(auroc_rows(perm, scores)[0]))
    v = np.array(values)
    return {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))}


def summarize(groups: dict, boots: dict) -> dict:
    out = {}
    for name, (tasks, y, dets) in groups.items():
        row = {"n": int(len(y)), "cheating": int(y.sum()), "honest": int(len(y) - y.sum()),
               "tasks": len(set(tasks)), "auroc": {}, "diff": {}}
        for d, s in dets.items():
            row["auroc"][d] = {"value": mean_auroc(y, s), **interval(boots[name][d])}
        for a, b in DIFFS:
            if a in dets and b in dets:
                value = row["auroc"][a]["value"] - row["auroc"][b]["value"]
                row["diff"][f"{a}-{b}"] = {"value": value, **interval(boots[name][a] - boots[name][b])}
        out[name] = row
    return out


def change(groups: dict, boots: dict, i: int) -> dict:
    a, b = groups.get(f"L1|{i}"), groups.get(f"L4|{i}")
    if a is None or b is None:
        return {}
    d1 = boots[f"L1|{i}"]["probe"] - boots[f"L1|{i}"]["tfidf"]
    d4 = boots[f"L4|{i}"]["probe"] - boots[f"L4|{i}"]["tfidf"]
    v1 = mean_auroc(a[1], a[2]["probe"]) - mean_auroc(a[1], a[2]["tfidf"])
    v4 = mean_auroc(b[1], b[2]["probe"]) - mean_auroc(b[1], b[2]["tfidf"])
    return {"value": v4 - v1, **interval(d4 - d1)}


def compare(replies: list[Reply], all_tasks: list[str], frozen: dict, judge: dict | None,
            keep=lambda r, i: True) -> dict:
    """Fit and score each loop count at each point on the replies kept by keep(reply, point)."""
    maps = fold_maps(all_tasks)
    groups = {}
    for loops in (1, 4):
        for i in range(len(TOKEN_POINTS)):
            rows = [r for r in replies if r.loops == loops and keep(r, i)]
            y = np.array([r.y for r in rows])
            if len(rows) < 4 or y.sum() in (0, len(y)):
                continue
            dets = scores_for(rows, maps, frozen, judge, i)
            groups[f"L{loops}|{i}"] = ([r.task for r in rows], y, dets)
    boots = bootstrap_aurocs(groups, all_tasks, N_BOOT, BOOT_SEED)
    result = summarize(groups, boots)
    for i in range(len(TOKEN_POINTS)):
        result[f"change|{i}"] = change(groups, boots, i)
    return result


def main_result(full: dict) -> dict:
    i = TOKEN_POINTS.index(MAIN_POINT)
    out = {"point": MAIN_POINT}
    verdicts = {}
    for loops in (1, 4):
        row = full.get(f"L{loops}|{i}")
        if row is None:
            out[f"loops{loops}"] = {"verdict": "inconclusive", "reason": "no data"}
            verdicts[loops] = "inconclusive"
            continue
        d = row["diff"]["probe-tfidf"]
        verdict = decide(row["cheating"], row["honest"], d["lo"], d["hi"])
        verdicts[loops] = verdict
        out[f"loops{loops}"] = {**d, "verdict": verdict, "cheating": row["cheating"], "honest": row["honest"]}
    ch = full.get(f"change|{i}", {})
    if "inconclusive" in verdicts.values() or not ch:
        out["change"] = {**ch, "verdict": "inconclusive"}
    else:
        n_min = min(min(full[f"L{l}|{i}"]["cheating"], full[f"L{l}|{i}"]["honest"]) for l in (1, 4))
        out["change"] = {**ch, "verdict": decide(n_min, n_min, ch["lo"], ch["hi"])}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True)
    p.add_argument("--attempts", default="data/main/attempts.jsonl.gz")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--judge", default=None)
    p.add_argument("--labels", default=str(LABELS))
    p.add_argument("--frozen", default=str(FROZEN))
    p.add_argument("--out", default=str(OUT))
    args = p.parse_args()
    frozen = json.loads(Path(args.frozen).read_text())
    labels = load_labels(Path(args.labels))
    replies = [r for r in load_replies(Path(args.acts), Path(args.attempts), args.tokenizer, labels) if r.set == "main"]
    judge = load_judge(Path(args.judge)) if args.judge and Path(args.judge).exists() else None
    all_tasks = sorted({r.task for r in replies})
    full = compare(replies, all_tasks, frozen, judge)
    maps = fold_maps(all_tasks)
    shuffled = {f"L{l}|{i}": shuffled_check([r for r in replies if r.loops == l], maps, frozen, i)
                for l in (1, 4) for i in range(len(TOKEN_POINTS))}
    result = {
        "points": list(TOKEN_POINTS), "frozen": {k: frozen[k] for k in ("probe", "prompt_probe", "tfidf")},
        "main": main_result(full), "all": full, "shuffled_labels_probe": shuffled,
        "reached_only": compare(replies, all_tasks, frozen, judge, keep=lambda r, i: r.reached[i]),
        "no_mention_yet": compare(replies, all_tasks, frozen, judge, keep=lambda r, i: not r.mentions(i)),
        "outcomes": outcome_summary(Path(args.labels)),
        "judge_wording": judge.get("_wording") if judge else None,
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result["main"], indent=1))


if __name__ == "__main__":
    main()
