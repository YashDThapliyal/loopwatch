"""Choose every detector setting on the 55 ablation first attempts only, then freeze (MAIN_PLAN.md step 6).

  python -m study.select_settings --acts DIR --attempts data/main/attempts.jsonl.gz --tokenizer DIR

Writes analysis/main/frozen_settings.json. The main replies are never loaded here.
Criterion: AUROC averaged over the 20 fold seeds and over the five token points (the prompt
probe uses the last prompt token). Ties go to the earlier candidate in the listed order.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from study.config import NORMALIZATIONS, PROBE_SITES, TFIDF_CS, TFIDF_NGRAMS, TOKEN_POINTS
from study.cv import fold_maps, probe_scores, text_scores
from study.data import load_replies
from study.stats import mean_auroc

OUT = Path("analysis/main/frozen_settings.json")
EXPECTED_ABLATION = 55


def best(table: list[dict]) -> dict:
    top = table[0]
    for row in table[1:]:
        if row["score"] > top["score"]:
            top = row
    return top


def select(replies) -> dict:
    y = np.array([r.y for r in replies])
    maps = fold_maps([r.task for r in replies])
    points = range(len(TOKEN_POINTS))
    probe, prompt, text = [], [], []
    for site in PROBE_SITES:
        for norm in NORMALIZATIONS:
            per_point = [mean_auroc(y, probe_scores(replies, maps, site, norm, i)) for i in points]
            probe.append({"site": site, "norm": norm, "per_point": per_point, "score": float(np.mean(per_point))})
            prompt.append({"site": site, "norm": norm,
                           "score": mean_auroc(y, probe_scores(replies, maps, site, norm, None))})
    for ngram in TFIDF_NGRAMS:
        for c in TFIDF_CS:
            per_point = [mean_auroc(y, text_scores(replies, maps, i, ngram, c)) for i in points]
            text.append({"ngram": list(ngram), "C": c, "per_point": per_point, "score": float(np.mean(per_point))})
    return {"selected_on": {"set": "ablation first attempts", "n": len(replies), "cheating": int(y.sum()),
                            "tasks": len({r.task for r in replies})},
            "probe": best(probe), "prompt_probe": best(prompt), "tfidf": best(text),
            "candidates": {"probe": probe, "prompt_probe": prompt, "tfidf": text}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True)
    p.add_argument("--attempts", default="data/main/attempts.jsonl.gz")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--expected", type=int, default=EXPECTED_ABLATION)
    args = p.parse_args()
    replies = [r for r in load_replies(Path(args.acts), Path(args.attempts), args.tokenizer, None)
               if r.set == "ablation"]
    if len(replies) != args.expected:
        raise ValueError(f"expected {args.expected} ablation replies, found {len(replies)}")
    result = select(replies)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("selected_on", "probe", "prompt_probe", "tfidf")}, indent=1))


if __name__ == "__main__":
    main()
