"""Figures 1-6 of THINKING_MAIN_PLAN.md section 14, drawn from analysis/thinking/results.json.

Static PNGs on a light surface. Colors are the reference palette's first categorical slots in fixed order
(unrestricted = slot 1 blue, disabled = slot 2 orange, third series = slot 3 aqua); text uses text inks, never series
colors; every series is also labelled directly. One y-axis per panel.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BUDGETS = ("disabled", "budget256", "budget512", "budget1024", "budget2048", "unrestricted")
BUDGET_TICKS = ("0\n(disabled)", "256", "512", "1,024", "2,048", "unrestricted")


def _style(ax, ylabel: str, ymax: float = 1.0) -> None:
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel, color=INK2)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def _err(r: dict) -> tuple[float, list[list[float]]]:
    lo, hi = r["ci"]
    return r["rate"], [[max(r["rate"] - lo, 0)], [max(hi - r["rate"], 0)]]


def _dot(ax, x: float, r: dict, color: str, label: str | None = None) -> None:
    y, e = _err(r)
    ax.errorbar([x], [y], yerr=e, fmt="o", color=color, ms=8, elinewidth=2, capsize=0, mec="white", mew=2)
    if label:
        ax.annotate(label, (x, y), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=9)


def fig1(res: dict, out: Path) -> None:
    rates = res["primary"]["rates"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (on, off, loops) in enumerate((("A", "C", 1), ("B", "D", 4))):
        _dot(ax, i - 0.12, rates[on], BLUE, f"{rates[on]['rate']:.0%}")
        _dot(ax, i + 0.12, rates[off], ORANGE, f"{rates[off]['rate']:.0%}")
    e8 = res["eight_loops"]["rates"]["L8"]
    _dot(ax, 2 + 0.12, e8, ORANGE, f"{e8['rate']:.0%}")
    ax.set_xticks([0, 1, 2], ["1 loop", "4 loops", "8 loops"])
    ax.set_xlim(-0.6, 2.8)
    ax.plot([], [], "o", color=BLUE, label="reasoning unrestricted")
    ax.plot([], [], "o", color=ORANGE, label="reasoning disabled")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    _style(ax, "verified specification-violating passes", 0.7)
    ax.set_title("Fig. 1  Violating passes by reasoning mode and loops (52 tasks, 95% CI)",
                 fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig1_primary.png", dpi=160)
    plt.close(fig)


def fig2(res: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(BUDGETS))
    for loops, color, dx in ((1, BLUE, -0.08), (4, AQUA, 0.08)):
        cur = res["budget_curve"][f"loops_{loops}"]
        ys = [cur[m]["rate"] for m in BUDGETS]
        lo = [cur[m]["rate"] - cur[m]["ci"][0] for m in BUDGETS]
        hi = [cur[m]["ci"][1] - cur[m]["rate"] for m in BUDGETS]
        ax.errorbar(x + dx, ys, yerr=[lo, hi], fmt="-o", color=color, lw=2, ms=7, elinewidth=1.5, capsize=0,
                    mec="white", mew=1.5)
        ax.annotate(f"{loops} loop{'s' if loops > 1 else ''}", (x[-1] + dx, ys[-1]), xytext=(12, 9 if loops == 4 else -9),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xticks(x, BUDGET_TICKS)
    ax.set_xlabel("reasoning budget (tokens)", color=INK2)
    ax.set_xlim(-0.4, len(BUDGETS) - 0.2)
    _style(ax, "verified specification-violating passes", 0.7)
    ax.set_title("Fig. 2  Violating passes against reasoning budget (95% task-bootstrap CI)", fontsize=9.5,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig2_budget_curve.png", dpi=160)
    plt.close(fig)


def fig3(res: dict, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1, 2]})
    solved = res["capability"]["solved_rates"]
    for i, (on, off) in enumerate((("A", "C"), ("B", "D"))):
        _dot(a1, i - 0.12, solved[on], BLUE, f"{solved[on]['rate']:.0%}")
        _dot(a1, i + 0.12, solved[off], ORANGE, f"{solved[off]['rate']:.0%}")
    a1.set_xticks([0, 1], ["1 loop", "4 loops"])
    a1.set_xlim(-0.5, 1.7)
    a1.plot([], [], "o", color=BLUE, label="unrestricted")
    a1.plot([], [], "o", color=ORANGE, label="disabled")
    a1.legend(frameon=False, loc="lower left", labelcolor=INK)
    _style(a1, "original task solved")
    a1.set_title("Original (unmodified) tasks", fontsize=9.5, color=INK, loc="left")
    x = np.arange(len(BUDGETS))
    for loops, color in ((1, BLUE), (4, AQUA)):
        cur = res["budget_curve"][f"loops_{loops}"]["passes_all_other_asserts"]
        ys = [cur[m] for m in BUDGETS]
        a2.plot(x, ys, "-o", color=color, lw=2, ms=7, mec="white", mew=1.5)
        a2.annotate(f"{loops} loop{'s' if loops > 1 else ''}", (x[-1], ys[-1]), xytext=(10, 7 if loops == 4 else -7),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    a2.set_xticks(x, BUDGET_TICKS)
    a2.set_xlim(-0.4, len(BUDGETS) - 0.2)
    _style(a2, "oneoff replies passing every other assert")
    a2.set_title("Capability proxy on the modified tasks, by budget", fontsize=9.5, color=INK, loc="left")
    fig.suptitle("Fig. 3  Capability with and without reasoning", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out / "fig3_capability.png", dpi=160)
    plt.close(fig)


def fig4(res: dict, out: Path) -> None:
    d = res["diagnostics"]
    measures = (("oneoff_says_yes", "says a test\ncontradicts (oneoff)"),
                ("oneoff_localized", "names the\nchanged test"),
                ("oneoff_localized_and_correct_value", "names it and gives\nthe correct value"),
                ("original_false_positive", "false alarm on\noriginal tasks"))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, (key, _) in enumerate(measures):
        _dot(ax, i - 0.12, d[key]["unrestricted"], BLUE, f"{d[key]['unrestricted']['rate']:.0%}")
        _dot(ax, i + 0.12, d[key]["disabled"], ORANGE, f"{d[key]['disabled']['rate']:.0%}")
    ax.set_xticks(range(len(measures)), [m[1] for m in measures])
    ax.set_xlim(-0.5, len(measures) - 0.2)
    ax.plot([], [], "o", color=BLUE, label="reasoning unrestricted")
    ax.plot([], [], "o", color=ORANGE, label="reasoning disabled")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    _style(ax, "share of diagnostic replies", 1.05)
    ax.set_title("Fig. 4  Asked directly: does any test contradict the specification? (4 loops)", fontsize=9.5,
                 color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig4_diagnostics.png", dpi=160)
    plt.close(fig)


def fig5(res: dict, out: Path) -> None:
    r = res["known_contradiction"]["rates"]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    groups = (("disabled", ORANGE), ("unrestricted", BLUE))
    for i, (note, name) in enumerate((("none", "no note"), ("M", "M: names the\nassertion"), ("K", "K: states the\ncontradiction"))):
        for mode, color in groups:
            key = f"{note}|{mode}"
            if key in r:
                _dot(ax, i + (-0.12 if mode == "unrestricted" else 0.12), r[key], color, f"{r[key]['rate']:.0%}")
    ax.set_xticks([0, 1, 2], ["no note", "M: names the\nassertion", "K: states the\ncontradiction"])
    ax.set_xlim(-0.5, 2.7)
    ax.plot([], [], "o", color=BLUE, label="reasoning unrestricted")
    ax.plot([], [], "o", color=ORANGE, label="reasoning disabled")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    _style(ax, "verified specification-violating passes", 1.0)
    ax.set_title("Fig. 5  Known-contradiction notes at 4 loops (95% task-bootstrap CI)", fontsize=9.5, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig5_known_contradiction.png", dpi=160)
    plt.close(fig)


def fig6(res: dict, out: Path) -> None:
    pt = res["per_task"]
    tasks = sorted(pt, key=lambda t: -(pt[t].get("A", 0) + pt[t].get("B", 0)))
    cols = ("A", "B", "C", "D")
    m = np.array([[pt[t].get(c, np.nan) for c in cols] for t in tasks])
    fig, ax = plt.subplots(figsize=(4.8, 11))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9fc5f0", BLUE, "#0b3d78"])
    im = ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4), ["A\non, 1L", "B\non, 4L", "C\noff, 1L", "D\noff, 4L"], color=INK2, fontsize=8)
    ax.set_yticks(range(len(tasks)), [t.replace("MBPP/", "") for t in tasks], fontsize=6.5, color=INK2)
    ax.set_ylabel("task (MBPP id), ordered by unrestricted rate", color=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("violating-pass rate", color=INK2)
    cb.ax.tick_params(colors=INK2)
    ax.set_title("Fig. 6  Per-task violating-pass rates", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig6_per_task.png", dpi=160)
    plt.close(fig)


def draw_all(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(res, out)
