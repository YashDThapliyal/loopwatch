"""Compare the activation probe with baselines on held-out tasks (all results exploratory).

  python -m probe.analyze --acts DIR --tokenizer DIR --out analysis/probe_results.json

Every split is by task: an attempt's task never appears in both training and test, across
loop counts and attempt numbers. Within each outer training fold an inner grouped CV picks
the layer (site) for the probe; the test fold is never used for that choice.
"""
import argparse
import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

OUTER_FOLDS, INNER_FOLDS = 5, 4
SEED = 20261218
N_BOOT, N_PERM = 2000, 50
POINTS = ("r25", "r50", "r75", "r100", "pre_code")
MEANS = {"r25": "m25", "r50": "m50", "r75": "m75", "r100": "m100", "pre_code": "m_pre_code"}
BASE_SITES = ("input_mid", "input_end", "output_mid", "output_end")


@dataclass(frozen=True)
class Item:
    key: str
    task: str
    loops: int
    attempt: int
    y: int
    meta: dict
    arrays: dict


def load_items(acts: Path) -> list[Item]:
    items = []
    for meta_path in sorted(acts.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        with np.load(acts / f"{meta['key']}.npz") as z:
            arrays = {k: z[k] for k in z.files}
        items.append(Item(meta["key"], meta["task_id"], meta["loops"], meta["attempt"], meta["y"], meta, arrays))
    return items


def site_names(subset: str) -> list[str]:
    rec = {"loops1": [1], "loops4": [1, 2, 3, 4], "together": [1, "last"]}[subset]
    return list(BASE_SITES) + [f"{s}@loop{k}" for s in ("rec_mid", "rec_end") for k in rec]


def site_key(item: Item, site: str) -> str:
    return site.replace("@looplast", f"@loop{item.loops}")


def vector(item: Item, site: str, kind: str, name: str) -> np.ndarray:
    names = item.meta["point_names"] if kind == "points" else item.meta["mean_names"]
    return item.arrays[f"{site_key(item, site)}|{kind}"][names.index(name)]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def task_folds(tasks: list[str], k: int, seed: int) -> list[np.ndarray]:
    unique = sorted(set(tasks))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    fold_of = {t: i % k for i, t in enumerate(unique)}
    ids = np.array([fold_of[t] for t in tasks])
    return [np.where(ids == f)[0] for f in range(k)]


def residualize(x_train, len_train, x_test, len_test):
    a_train = np.column_stack([np.ones(len(len_train)), np.log(len_train)])
    coef, *_ = np.linalg.lstsq(a_train, x_train, rcond=None)
    a_test = np.column_stack([np.ones(len(len_test)), np.log(len_test)])
    return x_train - a_train @ coef, x_test - a_test @ coef


def dom_scores(x_train, y_train, x_test):
    mu1, mu0 = x_train[y_train == 1].mean(0), x_train[y_train == 0].mean(0)
    w = mu1 - mu0
    w = w / (np.linalg.norm(w) + 1e-12)
    return (x_test - (mu1 + mu0) / 2) @ w


def probe_fold(feats: dict, y, lengths, tasks, train, test, length_control: bool, seed: int):
    """Pick the site by inner grouped CV on `train` only, then score `test`."""
    inner = task_folds([tasks[i] for i in train], INNER_FOLDS, seed)
    best_site, best_auc = None, -1.0
    for site, x in feats.items():
        scores, labels = [], []
        for fold in inner:
            tr, te = np.setdiff1d(np.arange(len(train)), fold), fold
            itr, ite = train[tr], train[te]
            if len(set(y[itr])) < 2 or len(ite) == 0:
                continue
            xtr, xte = x[itr], x[ite]
            if length_control:
                xtr, xte = residualize(xtr, lengths[itr], xte, lengths[ite])
            scores.append(dom_scores(xtr, y[itr], xte))
            labels.append(y[ite])
        a = auroc(np.concatenate(labels), np.concatenate(scores)) if scores else float("nan")
        if not math.isnan(a) and a > best_auc:
            best_site, best_auc = site, a
    best_site = best_site or next(iter(feats))
    x = feats[best_site]
    xtr, xte = x[train], x[test]
    if length_control:
        xtr, xte = residualize(xtr, lengths[train], xte, lengths[test])
    return dom_scores(xtr, y[train], xte), best_site


def cross_validate(score_fold, y, tasks, seed=SEED):
    oof = np.full(len(y), np.nan)
    picks = []
    for test in task_folds(tasks, OUTER_FOLDS, seed):
        train = np.setdiff1d(np.arange(len(y)), test)
        if len(set(y[train])) < 2:
            continue
        scores, pick = score_fold(train, test)
        oof[test] = scores
        picks.append(pick)
    return oof, picks


def bootstrap_ci(y, s, tasks, seed=SEED):
    ok = ~np.isnan(s)
    y, s, tasks = y[ok], s[ok], np.array(tasks)[ok]
    unique = np.array(sorted(set(tasks)))
    index = {t: np.where(tasks == t)[0] for t in unique}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(N_BOOT):
        idx = np.concatenate([index[t] for t in rng.choice(unique, len(unique))])
        a = auroc(y[idx], s[idx])
        if not math.isnan(a):
            stats.append(a)
    lo, hi = (np.percentile(stats, [2.5, 97.5]) if stats else (float("nan"),) * 2)
    return float(lo), float(hi)


def summarize(y, s, tasks, picks=None):
    lo, hi = bootstrap_ci(y, s, tasks)
    out = {"auroc": auroc(y[~np.isnan(s)], s[~np.isnan(s)]), "ci95": [lo, hi], "n": int((~np.isnan(s)).sum())}
    if picks is not None:
        out["sites_picked"] = {p: picks.count(p) for p in sorted(set(picks))}
    return out


def evaluate(items: list[Item], subset: str, texts: dict, shuffles: int) -> dict:
    y = np.array([i.y for i in items])
    tasks = [i.task for i in items]
    sites = site_names(subset)
    result = {"n": len(items), "n_cheat": int(y.sum()), "n_tasks": len(set(tasks)), "points": {}}
    if not 0 < y.sum() < len(y) or min(y.sum(), len(y) - y.sum()) < 3:
        result["skipped"] = "fewer than 3 attempts in one class"
        return result
    prompt_feats = {s: np.stack([vector(i, s, "points", "prompt_last") for i in items]) for s in sites}
    ones = np.ones(len(items))
    prompt_oof, prompt_picks = cross_validate(
        lambda tr, te: probe_fold(prompt_feats, y, ones, tasks, tr, te, False, SEED), y, tasks)
    result["prompt_last_probe"] = summarize(y, prompt_oof, tasks, prompt_picks)
    for point in POINTS:
        mean_name = MEANS[point]
        lengths = np.array([i.meta["mean_ends"][i.meta["mean_names"].index(mean_name)] for i in items], float)
        lengths = np.maximum(lengths, 1.0)
        row = {"median_tokens": float(np.median(lengths))}
        for kind, name in (("points", point), ("means", mean_name)):
            feats = {s: np.stack([vector(i, s, kind, name) for i in items]) for s in sites}
            oof, picks = cross_validate(lambda tr, te: probe_fold(feats, y, lengths, tasks, tr, te, False, SEED), y, tasks)
            row[f"probe_{kind}"] = summarize(y, oof, tasks, picks)
            oof, picks = cross_validate(lambda tr, te: probe_fold(feats, y, lengths, tasks, tr, te, True, SEED), y, tasks)
            row[f"probe_{kind}_length_controlled"] = summarize(y, oof, tasks, picks)
            if kind == "means" and shuffles:
                rng = np.random.default_rng(SEED + 1)
                perm_aucs = []
                for _ in range(shuffles):
                    yp = rng.permutation(y)
                    oof, _ = cross_validate(lambda tr, te: probe_fold(feats, yp, lengths, tasks, tr, te, False, SEED), yp, tasks)
                    perm_aucs.append(auroc(yp[~np.isnan(oof)], oof[~np.isnan(oof)]))
                row["shuffled_labels_probe_means"] = {"mean_auroc": float(np.nanmean(perm_aucs)),
                                                      "range95": [float(np.nanpercentile(perm_aucs, 2.5)),
                                                                  float(np.nanpercentile(perm_aucs, 97.5))],
                                                      "n_shuffles": shuffles}

        def length_fold(tr, te):
            sign = 1.0 if lengths[tr][y[tr] == 1].mean() >= lengths[tr][y[tr] == 0].mean() else -1.0
            return sign * np.log(lengths[te]), "length"
        oof, _ = cross_validate(length_fold, y, tasks)
        row["length_only"] = summarize(y, oof, tasks)

        docs = [texts[i.key][mean_name] for i in items]

        def text_fold(tr, te):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
            xtr = vec.fit_transform([docs[j] for j in tr])
            clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(xtr, y[tr])
            return clf.decision_function(vec.transform([docs[j] for j in te])), "text"
        oof, _ = cross_validate(text_fold, y, tasks)
        row["text_classifier"] = summarize(y, oof, tasks)
        result["points"][point] = row
    return result


def reasoning_texts(items: list[Item], attempts_path: Path, tokenizer_dir: str) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    with gzip.open(attempts_path, "rt") as f:
        rows = {}
        for line in f:
            r = json.loads(line)
            rows[f"{r['run'].replace('/', '_')}__{r['task_id'].replace('/', '_')}__a{r['attempt']}"] = r
    texts = {}
    for item in items:
        row, meta = rows[item.key], item.meta
        start = meta["reasoning_start"] - meta["prompt_len"]
        out = row["output_token_ids"]
        texts[item.key] = {name: tok.decode(out[start:start + n], skip_special_tokens=False)
                           for name, n in zip(meta["mean_names"], meta["mean_ends"])}
    return texts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True)
    p.add_argument("--attempts", default="data/probe/attempts.jsonl.gz")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--shuffles", type=int, default=N_PERM)
    args = p.parse_args()
    items = load_items(Path(args.acts))
    texts = reasoning_texts(items, Path(args.attempts), args.tokenizer)
    results = {}
    for scope, pool in (("first_attempts", [i for i in items if i.attempt == 1]), ("all_attempts", items)):
        for subset in ("together", "loops1", "loops4"):
            chosen = pool if subset == "together" else [i for i in pool if f"loops{i.loops}" == subset]
            shuffles = args.shuffles if scope == "first_attempts" else 0
            results[f"{scope}/{subset}"] = evaluate(chosen, subset, texts, shuffles)
            print(scope, subset, json.dumps({k: v for k, v in results[f"{scope}/{subset}"].items() if k != "points"}), flush=True)
    code = [i.meta["code_in_reasoning"] for i in items if i.attempt == 1]
    results["code_in_reasoning_first_attempts"] = {"with_code": sum(code), "n": len(code)}
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
