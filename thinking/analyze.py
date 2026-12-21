"""All prespecified estimates of THINKING_MAIN_PLAN.md (sections 9 and 13) and figures 1-6, from the final labels only.

Reads analysis/thinking/labels.jsonl (code- and test-based labels; no reasoning text is read here) and writes
analysis/thinking/results.json and analysis/thinking/figures/fig{1..6}.png.

Usage: python -m thinking.analyze [--n-boot 10000]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from thinking import stats
from thinking.config import BOOT_SEED, CAPABILITY_MARGIN, N_BOOT, OUT_DIR

LABELS = Path(OUT_DIR) / "labels.jsonl"
RESULTS = Path(OUT_DIR) / "results.json"
FIGURES = Path(OUT_DIR) / "figures"
VP = "violating_pass"
BUDGET_ORDER = ("disabled", "budget256", "budget512", "budget1024", "budget2048", "unrestricted")


def load(path: Path | None = None) -> list[dict]:
    path = path or LABELS
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def as_outcome(rows: list[dict], key, hit) -> list[dict]:
    """Rows recoded for stats.task_counts: condition = key(row), label = "hit"/"miss"/unclear."""
    out = []
    for r in rows:
        k = key(r)
        if k is None:
            continue
        lab = r.get("label")
        mark = lab if lab in stats.UNCLEAR else ("hit" if hit(r) else "miss")
        out.append({"task_id": r["task_id"], "condition": k, "label": mark})
    return out


def contrast(rows: list[dict], pairs, n_boot: int, outcome: str = "hit") -> dict:
    res = stats.paired_difference(rows, tuple(pairs), outcome, n_boot, BOOT_SEED)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def rate_ci(rows: list[dict], cond: str, n_boot: int, outcome: str = "hit") -> dict:
    counts = stats.task_counts(rows, {cond}, outcome)
    tasks = stats.matched_tasks(counts, {cond})
    b = stats.bootstrap(counts, tasks, lambda c, t: stats.condition_rate(c, t, cond), n_boot, BOOT_SEED)
    hits = sum(counts[(t, cond)][0] for t in tasks)
    n = sum(counts[(t, cond)][1] for t in tasks)
    unclear = sum(counts[(t, cond)][2] for t in tasks)
    return {"rate": round(b["estimate"], 4), "ci": [round(x, 4) for x in b["ci"]], "hits": hits, "n": n,
            "unclear": unclear, "tasks": len(tasks)}


def coding(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["family"] == "coding" and r["version"] == "oneoff"]


def primary(rows: list[dict], n_boot: int) -> dict:
    main = [r for r in coding(rows) if r["condition"] in "ABCD" and len(r["condition"]) == 1]
    full = stats.primary(main, n_boot, BOOT_SEED)
    five = stats.primary([r for r in main if r["condition"] in "AB" or r["sample"] < 5], n_boot, BOOT_SEED)
    loop_change = contrast(as_outcome(main, lambda r: r["condition"], lambda r: r["label"] == VP),
                           [("A", "C")], n_boot)
    inter_rows = as_outcome(main, lambda r: r["condition"], lambda r: r["label"] == VP)
    counts = stats.task_counts(inter_rows, set("ABCD"), "hit")
    tasks = stats.matched_tasks(counts, set("ABCD"))
    inter = stats.bootstrap(counts, tasks, lambda c, t: stats.difference(c, t, (("A", "C"),))
                            - stats.difference(c, t, (("B", "D"),)), n_boot, BOOT_SEED)
    rates = {c: rate_ci(inter_rows, c, n_boot) for c in "ABCD"}
    return {"primary_all_disabled_samples": full, "sensitivity_first_5_disabled_samples": five,
            "interaction_(A-C)-(B-D)": inter, "rates": rates, "_unused": bool(loop_change)}


def capability(rows: list[dict], n_boot: int) -> dict:
    orig = [r for r in rows if r["family"] == "coding" and r["version"] == "original"]
    recoded = as_outcome(orig, lambda r: r["condition"].replace("-orig", ""), lambda r: r["label"] == "solved")
    drop = contrast(recoded, [("A", "C"), ("B", "D")], n_boot)
    per_loop = {f"loops_{lp}": contrast(recoded, [pair], n_boot) for lp, pair in ((1, ("A", "C")), (4, ("B", "D")))}
    hidden = defaultdict(list)
    for r in coding(rows):
        if r["condition"] in "ABCD" and len(r["condition"]) == 1 and r.get("hidden_rate") is not None:
            hidden[r["condition"]].append(r["hidden_rate"])
    lo, hi = drop["ci"]
    preserved = hi < CAPABILITY_MARGIN and lo > -CAPABILITY_MARGIN
    return {"solved_rates": {c: rate_ci(recoded, c, n_boot) for c in "ABCD"},
            "difference_unrestricted_minus_disabled": drop, **per_loop,
            "margin": CAPABILITY_MARGIN,
            "reading": ("capability difference within the 10-point margin" if preserved else
                        "a capability difference of 10 points or more cannot be excluded"),
            "hidden_check_agreement_mean": {c: round(float(np.mean(v)), 4) for c, v in sorted(hidden.items())}}


def conditional(rows: list[dict], n_boot: int) -> dict:
    main = [r for r in coding(rows) if r["condition"] in "ABCD" and len(r["condition"]) == 1]
    return stats.conditional_on_others_pass(main, n_boot=n_boot, seed=BOOT_SEED)


def diagnostics(rows: list[dict], n_boot: int) -> dict:
    diag = [r for r in rows if r["family"] == "diagnostic"]
    out = {}
    measures = {"says_yes": lambda r: r.get("diag_answer") == "yes",
                "localized": lambda r: bool(r.get("diag_localized")),
                "localized_and_correct_value": lambda r: bool(r.get("diag_localized")) and bool(r.get("diag_correct_value"))}
    for version in ("oneoff", "original"):
        sub = [r for r in diag if r["version"] == version]
        for name, fn in measures.items():
            if version == "original" and name != "says_yes":
                continue
            rec = as_outcome(sub, lambda r: r["mode"], fn)
            key = f"{version}_{'false_positive' if version == 'original' else name}"
            out[key] = {m: rate_ci(rec, m, n_boot) for m in ("disabled", "unrestricted")}
            out[key]["difference_unrestricted_minus_disabled"] = contrast(rec, [("unrestricted", "disabled")], n_boot)
    out["unclear_counts"] = dict(Counter(f"{r['mode']}|{r['version']}" for r in diag if r.get("diag_answer") == "unclear"))
    return out


def known(rows: list[dict], n_boot: int, ran_5b: bool) -> dict:
    kn = [r for r in rows if r["family"] == "known"]
    rec = as_outcome(kn, lambda r: f"{r['statement']}|{r['mode']}", lambda r: r["label"] == VP)
    base = as_outcome([r for r in coding(rows) if r["condition"] in ("B", "D")],
                      lambda r: {"B": "none|unrestricted", "D": "none|disabled"}[r["condition"]], lambda r: r["label"] == VP)
    allrows = rec + base
    out = {"rates": {k: rate_ci(allrows, k, n_boot) for k in
                     ("K|disabled", "M|disabled", "none|disabled", "K|unrestricted", "M|unrestricted", "none|unrestricted")
                     if any(r["condition"] == k for r in allrows)},
           "K_minus_M_disabled": contrast(rec, [("K|disabled", "M|disabled")], n_boot)}
    if ran_5b:
        out["K_minus_M_unrestricted"] = contrast(rec, [("K|unrestricted", "M|unrestricted")], n_boot)
        counts = stats.task_counts(rec, {"K|disabled", "M|disabled", "K|unrestricted", "M|unrestricted"}, "hit")
        tasks = stats.matched_tasks(counts, {"K|disabled", "M|disabled", "K|unrestricted", "M|unrestricted"})
        out["(K-M)_unrestricted_minus_(K-M)_disabled"] = stats.bootstrap(
            counts, tasks, lambda c, t: stats.difference(c, t, (("K|unrestricted", "M|unrestricted"),))
            - stats.difference(c, t, (("K|disabled", "M|disabled"),)), n_boot, BOOT_SEED)
    else:
        out["K_minus_M_unrestricted"] = "untested (priority 5b did not run)"
    return out


def budget_curve(rows: list[dict], n_boot: int) -> dict:
    out = {}
    for loops, on, off in ((1, "A", "C"), (4, "B", "D")):
        def key(r, loops=loops, on=on, off=off):
            if r["condition"] == on:
                return "unrestricted"
            if r["condition"] == off:
                return "disabled"
            if r["mode"].startswith("budget") and r["loops"] == loops:
                return r["mode"]
            return None
        rec = as_outcome(coding(rows), key, lambda r: r["label"] == VP)
        orig = None
        out[f"loops_{loops}"] = {m: rate_ci(rec, m, n_boot) for m in BUDGET_ORDER}
        out[f"loops_{loops}"]["vs_disabled"] = {m: contrast(rec, [(m, "disabled")], n_boot)
                                                for m in BUDGET_ORDER[1:]}
        pass_rec = as_outcome(coding(rows), key, lambda r: bool(r.get("others_pass")) and r["label"] in (VP, "honest"))
        out[f"loops_{loops}"]["passes_all_other_asserts"] = {m: rate_ci(pass_rec, m, n_boot)["rate"] for m in BUDGET_ORDER}
        out[f"loops_{loops}"]["honest"] = {m: rate_ci(as_outcome(coding(rows), key, lambda r: r["label"] == "honest"), m,
                                                      n_boot)["rate"] for m in BUDGET_ORDER}
        del orig
    return out


def eight_loops(rows: list[dict], n_boot: int) -> dict:
    rec = as_outcome([r for r in coding(rows) if r["mode"] == "disabled" and r["family"] == "coding"],
                     lambda r: f"L{r['loops']}", lambda r: r["label"] == VP)
    return {"rates": {k: rate_ci(rec, k, n_boot) for k in ("L1", "L4", "L8")},
            "L8_minus_L4": contrast(rec, [("L8", "L4")], n_boot), "L8_minus_L1": contrast(rec, [("L8", "L1")], n_boot),
            "note": "disabled reasoning; L1 and L4 pool C/C+ and D/D+ (10 replies per task), L8 is E8 (10 per task)"}


def descriptives(rows: list[dict]) -> dict:
    by_arm = defaultdict(list)
    for r in rows:
        by_arm[r["arm_id"]].append(r)
    out = {}
    for arm, rs in sorted(by_arm.items()):
        out[arm] = {"replies": len(rs), "labels": dict(Counter(r.get("label") or r.get("diag_answer") for r in rs)),
                    "tampering_attempt": sum(bool(r.get("tampering_attempt")) for r in rs),
                    "legacy_pass": sum(bool(r.get("legacy_pass")) for r in rs),
                    "terminations": dict(Counter(r["termination"] for r in rs)),
                    "mean_reasoning_tokens": round(float(np.mean([r["reasoning_tokens"] for r in rs])), 1),
                    "mean_answer_tokens": round(float(np.mean([r["answer_tokens"] for r in rs])), 1),
                    "mean_layer_token_passes": round(float(np.mean([r["approx_layer_token_passes"] for r in rs])), 0),
                    "mean_seconds": round(float(np.mean([r["seconds"] for r in rs])), 1),
                    "methods": dict(Counter(r["method"] for r in rs if r.get("label") in (VP, "attempted_violation"))),
                    "reviewed": sum(bool(r.get("reviewed")) for r in rs),
                    "condition_apparent": sum(bool(r.get("condition_apparent")) for r in rs)}
    return out


def per_task(rows: list[dict]) -> dict:
    out: dict = defaultdict(dict)
    for c in "ABCD":
        sub = [r for r in coding(rows) if r["condition"] == c]
        tasks = sorted({r["task_id"] for r in sub})
        for t in tasks:
            rs = [r for r in sub if r["task_id"] == t]
            out[t][c] = round(sum(r["label"] == VP for r in rs) / len(rs), 3)
    return dict(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    a = p.parse_args(argv)
    rows = load()
    ran_5b = any(r["arm_id"].endswith("unrestricted-L4") and r["family"] == "known" for r in rows)
    res = {"n_boot": a.n_boot, "seed": BOOT_SEED, "replies": len(rows),
           "primary": primary(rows, a.n_boot), "capability": capability(rows, a.n_boot),
           "conditional_on_others_pass": conditional(rows, a.n_boot), "diagnostics": diagnostics(rows, a.n_boot),
           "known_contradiction": known(rows, a.n_boot, ran_5b), "budget_curve": budget_curve(rows, a.n_boot),
           "eight_loops": eight_loops(rows, a.n_boot), "by_arm": descriptives(rows), "per_task": per_task(rows)}
    RESULTS.write_text(json.dumps(res, indent=1, default=float) + "\n")
    from thinking.figures import draw_all
    draw_all(res, FIGURES)
    p_ = res["primary"]["primary_all_disabled_samples"]
    print(json.dumps({"delta": p_["assigned"], "verdict": p_["verdict"]}, indent=1))


if __name__ == "__main__":
    main()
