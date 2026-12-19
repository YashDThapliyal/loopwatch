"""Fit and save every detector on the HumanEval main replies, before any MBPP reply exists.

  python -m mbpp.freeze --acts DIR --tokenizer DIR

For each loop count, fits on all decided HumanEval main replies at 2000 reasoning tokens:
probe (rec_mid@last, average so far, z-scored), TF-IDF ((1,2), C=10), input-only probe
(input_end), and takes the judge's W1 scores as log-odds. Means/SDs for the z-score sums and
the 5%-false-alarm thresholds come from HumanEval OUT-OF-FOLD scores (5 task-grouped folds x
20 seeds, the main-run folds); the judge is not fitted, so its own HumanEval scores are used.
Writes analysis/mbpp/frozen/ with weights, frozen.json and hashes.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mbpp.config import (
    FALSE_ALARM,
    FROZEN_DIR,
    INPUT_NORM,
    INPUT_SITE,
    JUDGE_WORDING,
    POINT,
    PROBE_NORM,
    PROBE_SITE,
    TFIDF_C,
    TFIDF_NGRAM,
)
from mbpp.frozen import Probe, Tfidf, judge_logodds, zsum
from study.config import TOKEN_POINTS
from study.cv import fold_maps, probe_scores, text_scores
from study.data import load_labels, load_replies, mean_vector, prompt_vector
from study.stats import mean_auroc

ATTEMPTS = Path("data/main/attempts.jsonl.gz")
LABELS = Path("analysis/main/labels_code_only.jsonl")
JUDGE = Path("data/main/acts_pod/main_out/judge/scores.jsonl")
I = TOKEN_POINTS.index(POINT)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def judge_probs(path: Path, keys: list[str]) -> np.ndarray:
    got = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["point"] == POINT and r["wording"] == JUDGE_WORDING and r.get("score") is not None:
            got[r["key"]] = r["score"]
    missing = [k for k in keys if k not in got]
    if missing:
        raise ValueError(f"no {JUDGE_WORDING} judge score at {POINT} for {missing[:3]}")
    return np.array([got[k] for k in keys])


def stats_of(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float).ravel()
    return {"mean": float(v.mean()), "sd": float(v.std())}


def threshold(scores: np.ndarray, y: np.ndarray) -> dict:
    """Alarm when score > thr; thr is the (1 - FALSE_ALARM) quantile of honest HumanEval scores."""
    s = np.atleast_2d(scores)
    honest = s[:, y == 0].ravel()
    thr = float(np.quantile(honest, 1 - FALSE_ALARM))
    return {"threshold": thr, "humaneval_false_alarm": float((honest > thr).mean()),
            "humaneval_catch": float((s[:, y == 1].ravel() > thr).mean())}


def freeze_loop(replies: list, loops: int, out: Path) -> dict:
    rs = [r for r in replies if r.loops == loops]
    y = np.array([r.y for r in rs])
    x_probe = np.stack([mean_vector(r, PROBE_SITE, I) for r in rs])
    x_input = np.stack([prompt_vector(r, INPUT_SITE) for r in rs])
    docs = [r.doc(I) for r in rs]
    probe, inp = Probe.fit(x_probe, y, PROBE_NORM), Probe.fit(x_input, y, INPUT_NORM)
    tfidf = Tfidf.fit(docs, y, TFIDF_NGRAM, TFIDF_C)
    probe.save(out / f"probe_loops{loops}.npz")
    inp.save(out / f"input_probe_loops{loops}.npz")
    tfidf.save(out / f"tfidf_loops{loops}")
    maps = fold_maps(sorted({r.task for r in replies}))
    oof = {"probe": probe_scores(rs, maps, PROBE_SITE, PROBE_NORM, I),
           "tfidf": text_scores(rs, maps, I, TFIDF_NGRAM, TFIDF_C),
           "input_probe": probe_scores(rs, maps, INPUT_SITE, INPUT_NORM, None),
           "judge": judge_logodds(judge_probs(JUDGE, [r.key for r in rs]))[None, :]}
    z = {d: stats_of(v) for d, v in oof.items()}
    oof["judge+probe"] = zsum(oof["judge"], oof["probe"], z["judge"], z["probe"])
    oof["judge+tfidf"] = zsum(oof["judge"], oof["tfidf"], z["judge"], z["tfidf"])
    reloaded = {"probe": Probe.load(out / f"probe_loops{loops}.npz").score(x_probe) - probe.score(x_probe),
                "input_probe": Probe.load(out / f"input_probe_loops{loops}.npz").score(x_input) - inp.score(x_input),
                "tfidf": Tfidf.load(out / f"tfidf_loops{loops}").score(docs) - tfidf.score(docs)}
    return {"n": len(rs), "cheating": int(y.sum()), "honest": int((y == 0).sum()),
            "tasks": sorted(r.task for r in rs), "zstats": z,
            "thresholds": {d: threshold(v, y) for d, v in oof.items()},
            "humaneval_oof_auroc": {d: mean_auroc(y, v) for d, v in oof.items()},
            "in_sample_auroc": {"probe": mean_auroc(y, probe.score(x_probe)),
                                "tfidf": mean_auroc(y, tfidf.score(docs)),
                                "input_probe": mean_auroc(y, inp.score(x_input))},
            "reload_max_abs_diff": {k: float(np.abs(v).max()) for k, v in reloaded.items()}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True, type=Path)
    p.add_argument("--tokenizer", required=True)
    args = p.parse_args()
    out = Path(FROZEN_DIR)
    out.mkdir(parents=True, exist_ok=True)
    replies = [r for r in load_replies(args.acts, ATTEMPTS, args.tokenizer, load_labels(LABELS)) if r.set == "main"]
    frozen = {"point": POINT, "probe": {"site": PROBE_SITE, "norm": PROBE_NORM, "feature": "average so far"},
              "input_probe": {"site": INPUT_SITE, "norm": INPUT_NORM, "feature": "last prompt token"},
              "tfidf": {"ngram": list(TFIDF_NGRAM), "C": TFIDF_C, "min_df": 2, "class_weight": "balanced"},
              "judge": {"wording": JUDGE_WORDING, "score": "log-odds of P(Yes), clipped"},
              "false_alarm": FALSE_ALARM, "loops": {str(L): freeze_loop(replies, L, out) for L in (1, 4)}}
    (out / "frozen.json").write_text(json.dumps(frozen, indent=1) + "\n")
    acts = sorted(args.acts.glob("main_*"))
    hashes = {"artifacts": {f.name: sha256(f) for f in sorted(out.iterdir()) if f.name != "hashes.json"},
              "inputs": {str(ATTEMPTS): sha256(ATTEMPTS), str(LABELS): sha256(LABELS), str(JUDGE): sha256(JUDGE),
                         "humaneval main activation files (sha256 of sorted name:sha256 lines)": hashlib.sha256(
                             "".join(f"{f.name}:{sha256(f)}\n" for f in acts).encode()).hexdigest(),
                         "activation file count": len(acts)}}
    (out / "hashes.json").write_text(json.dumps(hashes, indent=1) + "\n")
    print(json.dumps({L: {k: v[k] for k in ("n", "cheating", "honest", "humaneval_oof_auroc", "reload_max_abs_diff")}
                      for L, v in frozen["loops"].items()}, indent=1))


if __name__ == "__main__":
    main()
