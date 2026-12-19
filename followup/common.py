"""Shared loading for the follow-up analyses: replies, labels, judge scores, documents, out-of-fold scores.

Everything here is deterministic. Expensive results (out-of-fold scores) are cached under
data/followup/cache/ (local only); deleting the cache changes nothing but the run time.
"""
from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path

import numpy as np

from followup.config import HUMANEVAL_ACTS, HUMANEVAL_JUDGE, MBPP_ACTS, MBPP_JUDGE, POINTS, TOKENIZER
from followup.texts import batch_c_tasks
from mbpp.config import FROZEN_DIR, JUDGE_WORDING
from mbpp.frozen import judge_logodds

CACHE = Path("data/followup/cache")
HE_ATTEMPTS = Path("data/main/attempts.jsonl.gz")
MBPP_ATTEMPTS = Path("data/mbpp/attempts.jsonl.gz")
HE_LABELS = Path("analysis/main/labels_code_only.jsonl")
MBPP_LABELS = Path("analysis/mbpp/labels.jsonl")
DETECTORS = ("probe", "input_probe", "tfidf", "judge")


def _labels(path: Path) -> dict[tuple[int, str], int | None]:
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {(int(r["loops"]), r["task_id"]): r["y"] for r in rows}


@functools.lru_cache(maxsize=None)
def humaneval() -> tuple:
    """The 210 decided HumanEval main replies (activations at all five points)."""
    from study.data import load_replies
    reps = load_replies(Path(HUMANEVAL_ACTS), HE_ATTEMPTS, TOKENIZER, _labels(HE_LABELS))
    return tuple(r for r in reps if r.set == "main")


@functools.lru_cache(maxsize=None)
def mbpp() -> tuple:
    """Every decided MBPP reply (144 tasks per loop count); use locked() for the 134 set."""
    from study.data import load_replies
    return tuple(load_replies(Path(MBPP_ACTS), MBPP_ATTEMPTS, TOKENIZER, _labels(MBPP_LABELS), counts=(2000,)))


@functools.lru_cache(maxsize=None)
def _batch_c() -> frozenset:
    return frozenset(batch_c_tasks())


def locked(r) -> bool:
    return r.task not in _batch_c()


def subset(reps, loops: int | None = None, locked_only: bool = False) -> list:
    return [r for r in reps if (loops is None or r.loops == loops) and (not locked_only or locked(r))]


def judge_humaneval() -> dict[tuple[str, int], float]:
    out = {}
    for line in Path(HUMANEVAL_JUDGE).read_text().splitlines():
        r = json.loads(line)
        if r["wording"] == JUDGE_WORDING and r.get("score") is not None:
            out[(r["key"], r["point"])] = float(judge_logodds(np.array([r["score"]]))[0])
    return out


def judge_mbpp() -> dict[str, float]:
    out = {}
    for path in MBPP_JUDGE:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r["point"] == 2000 and r["wording"] == JUDGE_WORDING and r.get("score") is not None:
                out[r["key"]] = float(judge_logodds(np.array([r["score"]]))[0])
    return out


def frozen() -> dict:
    return json.loads((Path(FROZEN_DIR) / "frozen.json").read_text())


@functools.lru_cache(maxsize=None)
def documents() -> dict[str, tuple[str, ...]]:
    """key -> TF-IDF document (task prompt + reasoning so far) at each saved point, decoded as study.data does,
    without loading activations. HumanEval keys have five points, MBPP keys one (2000)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    out = {}
    for acts, attempts in ((Path(HUMANEVAL_ACTS), HE_ATTEMPTS), (Path(MBPP_ACTS), MBPP_ATTEMPTS)):
        with gzip.open(attempts, "rt") as f:
            rows = {r["key"]: r for r in map(json.loads, f)}
        for meta_path in sorted(acts.glob("*.json")):
            meta = json.loads(meta_path.read_text())
            row = rows.get(meta["key"])
            if row is None or row.get("set") == "ablation":
                continue
            start = meta["reasoning_start"] - meta["prompt_len"]
            outids = row["output_token_ids"]
            out[meta["key"]] = tuple(row["task_text"] + "\n\n" + tok.decode(outids[start:start + e], skip_special_tokens=False)
                                     for e in meta["mean_ends"])
    return out


def humaneval_oof(loops: int, i: int) -> dict[str, np.ndarray]:
    """Out-of-fold scores (20 seeds x replies) of the four frozen-setting detectors at point i, on all decided
    HumanEval main replies at this loop count (the main run's folds). Cached."""
    path = CACHE / f"he_oof_L{loops}_p{POINTS[i]}.npz"
    reps = subset(humaneval(), loops)
    keys = [r.key for r in reps]
    if path.exists():
        with np.load(path) as z:
            if list(z["keys"]) == keys:
                return {d: z[d] for d in DETECTORS}
    from study.cv import fold_maps, probe_scores, text_scores
    f = frozen()
    maps = fold_maps(sorted({r.task for r in humaneval()}))
    judge = judge_humaneval()
    out = {"probe": probe_scores(reps, maps, f["probe"]["site"], f["probe"]["norm"], i),
           "input_probe": probe_scores(reps, maps, f["input_probe"]["site"], f["input_probe"]["norm"], None),
           "tfidf": text_scores(reps, maps, i, tuple(f["tfidf"]["ngram"]), f["tfidf"]["C"]),
           "judge": np.array([[judge[(k, POINTS[i])] for k in keys]])}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, keys=np.array(keys), **out)
    return out


def mbpp_frozen(loops: int) -> tuple[list, dict[str, np.ndarray]]:
    """All decided MBPP replies at this loop count with the frozen detectors' scores (no fitting)."""
    from mbpp.evaluate import scores_for
    reps = subset(mbpp(), loops)
    probs = {}
    for path in MBPP_JUDGE:
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            if r["point"] == 2000 and r["wording"] == JUDGE_WORDING and r.get("score") is not None:
                probs[r["key"]] = r["score"]
    s = scores_for(reps, loops, frozen(), probs)
    return reps, {d: s[d] for d in ("probe", "input_probe", "tfidf", "judge", "judge+probe", "judge+tfidf")}


def zstats(loops: int) -> dict:
    return frozen()["loops"][str(loops)]["zstats"]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
