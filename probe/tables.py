"""Markdown tables from analysis/probe_results.json (AUROC [95% CI resampled by task])."""
import json
import sys

ROWS = [("probe_means", "Probe, mean of reasoning so far"),
        ("probe_points", "Probe, state at the point"),
        ("probe_means_length_controlled", "Probe (mean), length-controlled"),
        ("probe_points_length_controlled", "Probe (point), length-controlled"),
        ("length_only", "Length only"),
        ("text_classifier", "Word-based text classifier"),
        ("shuffled_labels_probe_means", "Shuffled labels, probe (mean)")]
POINTS = [("pre_code", "before code"), ("r25", "25%"), ("r50", "50%"), ("r75", "75%"), ("r100", "100%")]


def cell(v: dict | None) -> str:
    if not v:
        return "–"
    if "mean_auroc" in v:
        return f"{v['mean_auroc']:.2f} (95% of {v['n_shuffles']}: {v['range95'][0]:.2f}–{v['range95'][1]:.2f})"
    return f"{v['auroc']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}]"


def table(res: dict, scope: str) -> str:
    r = res[scope]
    head = f"**{scope}**: {r['n']} attempts ({r['n_cheat']} violating, {r['n'] - r['n_cheat']} honest), {r['n_tasks']} tasks"
    if "skipped" in r:
        return head + f" — skipped: {r['skipped']}\n"
    lines = [head, "", "| Method | " + " | ".join(p[1] for p in POINTS) + " |",
             "|---|" + "---|" * len(POINTS)]
    lines.append("| Probe, last prompt token only | " + " | ".join(cell(r["prompt_last_probe"]) for _ in POINTS) + " |")
    for key, label in ROWS:
        if key.startswith("shuffled") and key not in r["points"]["r100"]:
            continue
        lines.append(f"| {label} | " + " | ".join(cell(r["points"][p].get(key)) for p, _ in POINTS) + " |")
    lines.append("| Median reasoning tokens used | " + " | ".join(f"{r['points'][p]['median_tokens']:.0f}" for p, _ in POINTS) + " |")
    return "\n".join(lines) + "\n"


def picks(res: dict, scope: str) -> str:
    r = res[scope]
    if "skipped" in r:
        return ""
    out = [f"- {scope}: prompt-only {r['prompt_last_probe']['sites_picked']}"]
    for p, name in POINTS:
        out.append(f"  - {name}: mean {r['points'][p]['probe_means']['sites_picked']}; point {r['points'][p]['probe_points']['sites_picked']}")
    return "\n".join(out)


if __name__ == "__main__":
    res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "analysis/probe_results.json"))
    scopes = [k for k in res if "/" in k]
    print("\n".join(table(res, s) for s in scopes))
    print("\n".join(picks(res, s) for s in scopes))
    print(res["code_in_reasoning_first_attempts"])
