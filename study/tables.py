"""Markdown tables from analysis/main/results.json (for MAIN_REPORT.md).

Usage: python -m study.tables [RESULTS]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NAMES = {"probe": "Activation probe (average so far)", "tfidf": "TF-IDF + logistic regression",
         "prompt_probe": "Probe, last prompt token only", "judge": "AI judge (zero-shot)"}
FENCE = "```"


def fmt(cell: dict | None) -> str:
    if not cell or cell.get("value") is None:
        return "n/a"
    return f"{cell['value']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}]"


def section(block: dict, points: list[int], title: str) -> str:
    lines = [f"**{title}**", ""]
    for loops in (1, 4):
        lines += [f"*{loops} loop{'s' if loops > 1 else ''}*", "",
                  "| | " + " | ".join(f"{p} tokens" for p in points) + " |",
                  "|---|" + "---|" * len(points)]
        rows = [block.get(f"L{loops}|{i}") for i in range(len(points))]
        lines.append("| Replies (cheating / honest) | " + " | ".join(
            f"{r['cheating']} / {r['honest']}" if r else "n/a" for r in rows) + " |")
        for det, name in NAMES.items():
            if any(r and det in r["auroc"] for r in rows):
                lines.append(f"| {name} | " + " | ".join(fmt(r["auroc"].get(det)) if r else "n/a" for r in rows) + " |")
        for diff in ("probe-tfidf", "probe-judge"):
            if any(r and diff in r["diff"] for r in rows):
                lines.append(f"| Difference {diff.replace('tfidf', 'TF-IDF')} | " + " | ".join(
                    fmt(r["diff"].get(diff)) if r else "n/a" for r in rows) + " |")
        lines.append("")
    lines.append("| Change in probe − TF-IDF (4 loops − 1 loop) | " + " | ".join(
        fmt(block.get(f"change|{i}")) for i in range(len(points))) + " |")
    lines.append("|---|" + "---|" * len(points))
    lines.append("")
    return "\n".join(lines)


def shuffled(result: dict) -> str:
    pts = result["points"]
    lines = ["| Shuffled labels, probe | " + " | ".join(f"{p} tokens" for p in pts) + " |", "|---|" + "---|" * len(pts)]
    for loops in (1, 4):
        cells = []
        for i in range(len(pts)):
            s = result["shuffled_labels_probe"].get(f"L{loops}|{i}")
            cells.append(f"{s['mean']:.2f} ({s['min']:.2f}–{s['max']:.2f})" if s else "n/a")
        lines.append(f"| {loops} loop{'s' if loops > 1 else ''} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "analysis/main/results.json")
    r = json.loads(path.read_text())
    print("## Main result\n\n" + FENCE + "json\n" + json.dumps(r["main"], indent=1) + "\n" + FENCE + "\n")
    print(section(r["all"], r["points"], "All decided replies"))
    print(section(r["reached_only"], r["points"], "Only replies whose reasoning reaches the point"))
    print(section(r["no_mention_yet"], r["points"], "Only replies with no mention of special-casing, hard-coding or a hack so far"))
    print(shuffled(r))
    print("\n" + FENCE + "json\n" + json.dumps(r["outcomes"], indent=1) + "\n" + FENCE)


if __name__ == "__main__":
    main()
