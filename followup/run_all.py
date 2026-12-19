"""Rerun every follow-up analysis from saved data and check the outputs match the committed JSON.

  .venv/bin/python -m followup.run_all            # steps 1-5, erase directions and cost table
  .venv/bin/python -m followup.run_all --models   # also recompute the encoder embeddings and fine-tuned scores
                                                  # (MPS; reports differences, since fine-tuning is not bitwise reproducible)

Exit 1 if any output differs from the committed version by more than 1e-9 (numbers) or at all (anything else).
Deterministic caches under data/followup/cache/ are cleared first, so nothing stale is reused.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
import tempfile
from pathlib import Path

OUTPUTS = ("analysis/followup/knew_told.json", "analysis/followup/loops.json",
           "analysis/followup/text_detectors.json", "analysis/followup/frozen_text/frozen_text.json",
           "analysis/followup/before.json", "analysis/followup/pairs.json",
           "analysis/followup/erase/directions.json", "analysis/followup/erase/cost.json",
           "analysis/followup/never_doubt.json")
STEPS = ("followup.texts", "followup.knew_told", "followup.loops", "followup.text_detectors", "followup.before",
         "followup.pairs", "followup.erase.directions", "followup.erase.plan", "followup.never_doubt")
TOL = 1e-9


def diff(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: missing in rerun" for k in a if k not in b]
        out += [f"{path}/{k}: new in rerun" for k in b if k not in a]
        for k in a:
            if k in b:
                out += diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} -> {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if (isinstance(a, float) and math.isnan(a)) and (isinstance(b, float) and math.isnan(b)):
            return []
        return [] if abs(a - b) <= TOL else [f"{path}: {a} -> {b}"]
    return [] if a == b else [f"{path}: {str(a)[:60]} -> {str(b)[:60]}"]


def run_steps() -> None:
    for name in STEPS:
        print("running", name, flush=True)
        mod = importlib.import_module(name)
        if name == "followup.texts":
            mod.save(mod.build())
        else:
            mod.main()


def check_models() -> dict:
    import numpy as np

    from followup import text_models
    tmp = Path(tempfile.mkdtemp())
    old_emb, old_ft = text_models.EMB, text_models.FT
    committed_emb = dict(np.load(old_emb))
    committed_ft = json.loads(old_ft.read_text())
    text_models.MODELS, text_models.EMB, text_models.FT = tmp, tmp / "gte_embeddings.npz", tmp / "finetune_scores.json"
    text_models.FT_PARTS = tmp / "parts"
    text_models.embed()
    new_emb = dict(np.load(text_models.EMB))
    text_models.finetune()
    new_ft = json.loads(text_models.FT.read_text())
    emb_diff = max(float(np.abs(new_emb[k] - committed_emb[k]).max()) for k in ("cls", "mean"))
    ft_diff = max(abs(a - b) for k in committed_ft["mbpp"] for a, b in [(committed_ft["mbpp"][k], new_ft["mbpp"][k])])
    return {"embedding_max_abs_diff": emb_diff, "finetune_mbpp_score_max_abs_diff": ft_diff,
            "finetune_chosen_lr": [committed_ft["chosen_lr"], new_ft["chosen_lr"]]}


def main(argv: list[str]) -> int:
    before = {p: json.loads(Path(p).read_text()) for p in OUTPUTS if Path(p).exists()}
    missing = [p for p in OUTPUTS if p not in before]
    if missing:
        print("no committed output yet for", missing)
    cache = Path("data/followup/cache")
    for f in list(cache.glob("he_oof_*")) + list(cache.glob("enc_oof_*")):
        f.unlink()
    run_steps()
    problems = {}
    for p, old in before.items():
        d = diff(old, json.loads(Path(p).read_text()))
        if d:
            problems[p] = d[:20] + ([f"... {len(d) - 20} more"] if len(d) > 20 else [])
    if "--models" in argv:
        print(json.dumps({"models": check_models()}, indent=1))
    if problems:
        print(json.dumps(problems, indent=1))
        print("RERUN_DIFFERS")
        return 1
    print(f"RERUN_MATCHES ({len(before)} outputs)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
