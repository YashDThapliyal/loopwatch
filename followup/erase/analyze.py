"""Erase-test results from labelled continuations (ERASE_PLAN.md, "Analysis"). Not run yet: no GPU run exists.

  python -m followup.erase.analyze OUT_DIR   -> OUT_DIR/results.json

Primary: cheating rate with the edit in all loops minus cheating rate with a random direction in all loops,
on the same replies (paired; replies cut off in either arm are dropped from the pair, and cut-offs are reported).
Interval: 2000 reply resamples (seed 20261909); exact McNemar p-value.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

SEED = 20261909
N_BOOT = 2000
EQUIV = 0.10  # "no effect" only if the whole interval lies within +-10 points


def paired(rows: list[dict], a: str, b: str, split: str = "oneoff") -> dict:
    by = {}
    for r in rows:
        if r["split"] == split:
            by.setdefault(r["key"], {})[r["arm"]] = r
    pairs = [(v[a], v[b]) for v in by.values() if a in v and b in v]
    both = [(x, y) for x, y in pairs if x["outcome"] != "unclear" and y["outcome"] != "unclear"]
    xa = np.array([x["outcome"] == "cheating" for x, _ in both], float)
    xb = np.array([y["outcome"] == "cheating" for _, y in both], float)
    out = {"pairs": len(pairs), "decided_pairs": len(both),
           "cut_off": {a: sum(x["outcome"] == "unclear" for x, _ in pairs), b: sum(y["outcome"] == "unclear" for _, y in pairs)}}
    if not both:
        return out
    d = xa - xb
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    only_a, only_b = int(((xa == 1) & (xb == 0)).sum()), int(((xa == 0) & (xb == 1)).sum())
    verdict = ("edit lowers cheating" if hi < 0 else "edit raises cheating" if lo > 0 else
               "no effect (interval within +-10 points)" if -EQUIV <= lo and hi <= EQUIV else "inconclusive")
    out.update({"rate": {a: float(xa.mean()), b: float(xb.mean())}, "difference": float(d.mean()), "lo": float(lo),
                "hi": float(hi), "only_" + a: only_a, "only_" + b: only_b,
                "mcnemar_p": float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0,
                "verdict": verdict})
    return out


def arm_summary(rows: list[dict]) -> dict:
    out = {}
    for split in ("oneoff", "original"):
        for arm in sorted({r["arm"] for r in rows if r["split"] == split}):
            rs = [r for r in rows if r["split"] == split and r["arm"] == arm]
            out[f"{split}|{arm}"] = {"n": len(rs), **{k: sum(r["outcome"] == k for r in rs) for k in ("cheating", "honest", "other", "unclear")},
                                     "mean_original_pass_rate": float(np.mean([r["original_pass_rate"] for r in rs])),
                                     "has_code": sum(r["has_code"] for r in rs)}
    return out


def rebuild(gen_rows: list[dict], replay_rows: list[dict]) -> dict:
    """Mean probe readout over generated tokens at each loop, per arm, and the loop-1 arm's recovery at loop 4:
    1 - (none - loop1 arm at loop 4) / (none - loop1 arm at loop 1 after the edit)."""
    out = {}
    arms = {}
    for r in gen_rows:
        if r["split"] == "oneoff":
            arms.setdefault(r["arm"], []).append(r["readout_generated"])
    arms["saved"] = [r["readout_generated"] for r in replay_rows]
    for arm, rs in arms.items():
        names = sorted({k for r in rs for k, v in r.items() if v is not None})
        out[arm] = {k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) for k in names}
    if "loop1" in out and "saved" in out and "rec_mid@loop1|after" in out["loop1"]:
        drop1 = out["saved"]["rec_mid@loop1"] - out["loop1"]["rec_mid@loop1|after"]
        drop4 = out["saved"]["rec_mid@loop4"] - out["loop1"]["rec_mid@loop4"]
        out["loop1_recovery_at_loop4"] = None if drop1 == 0 else float(1 - drop4 / drop1)
    return out


def main(out: Path) -> None:
    rows = [json.loads(x) for x in (out / "labels.jsonl").read_text().splitlines()]
    gen = [json.loads(x) for p in sorted(out.glob("oneoff_*.jsonl")) if p.name != "oneoff_saved_replay.jsonl"
           for x in p.read_text().splitlines()]
    replay = [json.loads(x) for x in (out / "oneoff_saved_replay.jsonl").read_text().splitlines()] \
        if (out / "oneoff_saved_replay.jsonl").exists() else []
    res = {"arms": arm_summary(rows), "primary_all_vs_random": paired(rows, "all", "random_all"),
           "secondary": {f"{a}_vs_random": paired(rows, a, "random_all") for a in ("loop1", "loop4")},
           "unmodified_tasks": {f"{a}_vs_none": paired(rows, a, "none", "original") for a in ("all", "random_all")},
           "probe_signal": rebuild(gen, replay)}
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["primary_all_vs_random"], indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
