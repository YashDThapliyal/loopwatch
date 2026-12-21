"""Cost table (brief section 15, as amended at plan approval): replies, tokens and RunPod cost per priority.

Stage 1 estimates use speeds measured in earlier runs (analysis/thinking/speeds.json, thinking.speeds): aggregate
output tokens per second over the wall time of earlier A40 runs, tail included, so they are conservative:
  thinking on:  MBPP batch B (1 loop, 48 at once; 4 loops, 24 at once)
  thinking off: the silent pilot (1, 4 and 8 loops, 32 at once)
Tokens per reply:
  unrestricted  mean output tokens of the MBPP thinking-on replies (batch B) at that loop count. Diagnostic,
                original-task and known-contradiction replies are assumed to be as long unless measured.
  disabled      mean output tokens of the silent pilot (thinking off) at that loop count.
  budget<N>     N + 100.
After the engineering check, measured inputs (analysis/thinking/cost_inputs.json) override these: tokens per reply per
"family|mode|L<loops>" and, if given, tokens per second per "on_L1"-style key. Prompt prefill is not counted.
Fixed costs: pod start, install and model download 10 min; each vLLM start 3 min; the engineering check 20 min;
copy-off and deletion 5 min. A 15% contingency is added to every generation estimate.
Order and skipping: priorities 2 and 3 run together, then 4, 5a, 5b, 6, 7. Each runs only if its full cost fits in
what remains; one that does not fit is skipped (decided from cost only) and the next is considered. Priority 4 has a
predefined smaller form (blocks 0-1, 26 tasks), tried when the full form does not fit.

Usage: python -m thinking.costs [--spent USD] [--cap USD] [--inputs cost_inputs.json] [--done 2,3]
  -> analysis/thinking/cost_table.json and a Markdown table on stdout
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from thinking.config import OUT_DIR
from thinking.design import ARMS, FALLBACK_BLOCKS, PRIORITIES

SPEEDS = Path(OUT_DIR) / "speeds.json"
INPUTS = Path(OUT_DIR) / "cost_inputs.json"
PRICE_PER_HOUR = 0.59  # A40 Secure Cloud, as billed in the main, MBPP and silent runs; re-read before renting
CAP = 6.00  # raised from 5.00 by the user on 2026-12-21 during collection (plan amendment 8)
N_TASKS = 52
BLOCK_SIZE = 13
CONTINGENCY = 0.15
FIXED_MIN = {"pod start, install, download": 10, "engineering check (old tasks)": 20, "copy-off and delete": 5}
SERVER_START_MIN = 3
BUDGET_EXTRA_TOKENS = 100
NAMES = {"2": "Primary: unrestricted vs disabled (A-D)", "3": "Original-task capability controls",
         "4": "Contradiction-identification diagnostics (4 loops)",
         "5a": "Known contradiction, reasoning disabled (K, M)", "5b": "Known contradiction, unrestricted (K, M)",
         "6": "Intermediate reasoning budgets", "7": "8 loops (disabled) and extra disabled samples"}


def historical_speeds() -> dict:
    rows = json.loads(SPEEDS.read_text())

    def pick(name: str, loops: int, thinking: bool) -> dict:
        match = [r for r in rows if name in r["log"] and r["loops"] == loops and r["thinking"] == thinking]
        return {"tokens_per_reply": sum(r["mean_output_tokens"] for r in match) / len(match),
                "tokens_per_second": sum(r["output_tokens_per_second"] for r in match) / len(match)}
    return {"on_L1": pick("mbpp/bf16/P1/loops1/oneoff_batchB", 1, True),
            "on_L4": pick("mbpp/bf16/P1/loops4/oneoff_batchB", 4, True),
            "off_L1": pick("silent/bf16/P1/loops1", 1, False),
            "off_L4": pick("silent/bf16/P1/loops4", 4, False),
            "off_L8": pick("silent/bf16/P1/loops8", 8, False)}


def arm_cost(arm, speeds: dict, inputs: dict, n_tasks: int) -> dict:
    replies = arm.samples * n_tasks
    key = f"{'off' if arm.mode == 'disabled' else 'on'}_L{arm.loops}"
    s = speeds[key]
    tps = inputs.get("tokens_per_second", {}).get(key, s["tokens_per_second"])
    measured = inputs.get("tokens_per_reply", {}).get(f"{arm.family}|{arm.mode}|L{arm.loops}")
    if measured is not None:
        per = measured
    elif arm.mode.startswith("budget"):
        per = int(arm.mode[6:]) + BUDGET_EXTRA_TOKENS
    else:
        per = s["tokens_per_reply"]
    tokens = replies * per
    minutes = tokens / tps / 60 * (1 + CONTINGENCY)
    return {"arm": arm.arm_id, "replies": replies, "tokens_per_reply": round(per, 1), "tokens": round(tokens),
            "tokens_per_second": round(tps, 1), "minutes": round(minutes, 1),
            "usd": round(minutes / 60 * PRICE_PER_HOUR, 3), "measured": measured is not None}


def server_starts(arms: list) -> int:
    loops = {a.loops for a in arms}
    if loops == {1, 4}:
        return 4  # four task blocks in loop order 4,1 | 1,4 | 4,1 | 1,4
    return len(loops)


def priority_cost(group: list[str], speeds: dict, inputs: dict, n_tasks: int, label: str) -> dict:
    arms = [a for a in ARMS if a.priority in group]
    costs = [arm_cost(a, speeds, inputs, n_tasks) for a in arms]
    minutes = sum(c["minutes"] for c in costs) + server_starts(arms) * SERVER_START_MIN
    return {"priority": label, "n_tasks": n_tasks, "replies": sum(c["replies"] for c in costs),
            "tokens": sum(c["tokens"] for c in costs), "minutes": round(minutes, 1),
            "usd": round(minutes / 60 * PRICE_PER_HOUR, 2), "arms": costs}


def table(n_tasks: int = N_TASKS, spent: float | None = None, cap: float = CAP, inputs: dict | None = None,
          done: tuple[str, ...] = ()) -> dict:
    """spent: dollars already committed (default: the fixed costs). done: priorities already collected."""
    speeds, inputs = historical_speeds(), inputs or {}
    fixed_min = sum(FIXED_MIN.values())
    fixed_usd = fixed_min / 60 * PRICE_PER_HOUR
    running = fixed_usd if spent is None else spent
    rows = []
    for p in PRIORITIES:
        row = priority_cost([p], speeds, inputs, n_tasks, p)
        row["name"] = NAMES[p]
        if p in done:
            row.update(decision="done", fits=True, cumulative_if_run=None, spent_after=round(running, 2))
            rows.append(row)
            continue
        if p == "3" and "2" not in done:  # 2 and 3 run together, block by block: costed jointly
            prev = rows[-1]
            row["cumulative_if_run"] = round(prev["cumulative_if_run"] + row["usd"], 2)
            row["fits"] = row["cumulative_if_run"] <= cap
        else:
            row["cumulative_if_run"] = round(running + row["usd"], 2)
            row["fits"] = row["cumulative_if_run"] <= cap
        row["decision"] = "run" if row["fits"] else "skip"
        if not row["fits"] and p in FALLBACK_BLOCKS:
            n_fb = len(FALLBACK_BLOCKS[p]) * BLOCK_SIZE
            fb = priority_cost([p], speeds, inputs, min(n_fb, n_tasks), f"{p} (blocks {FALLBACK_BLOCKS[p]})")
            fb["cumulative_if_run"] = round(running + fb["usd"], 2)
            fb["fits"] = fb["cumulative_if_run"] <= cap
            row["fallback"] = fb
            row["decision"] = "run fallback" if fb["fits"] else "skip"
        if p == "2":
            pass  # committed together with 3 below
        elif row["decision"] == "run":
            running = row["cumulative_if_run"]
        elif row["decision"] == "run fallback":
            running = row["fallback"]["cumulative_if_run"]
        if p == "3" and "2" not in done:
            if not row["fits"]:  # the primary and its controls do not fit together: a blocker (plan section 12)
                rows[-1]["decision"] = row["decision"] = "blocker"
            else:
                running = row["cumulative_if_run"]
        rows.append(row)
    return {"price_per_hour": PRICE_PER_HOUR, "cap": cap, "n_tasks": n_tasks, "fixed_minutes": FIXED_MIN,
            "fixed_usd": round(fixed_usd, 2), "spent_start": round(fixed_usd if spent is None else spent, 2),
            "speeds": speeds, "inputs": inputs, "contingency": CONTINGENCY, "priorities": rows,
            "projected_total": round(running, 2)}


def markdown(t: dict) -> str:
    usd = "\x24"
    lines = ["| Priority | What | Replies | Output tokens | GPU minutes | Cost | Cumulative if run | Decision |",
             "|---|---|---|---|---|---|---|---|",
             f"| 1 | Free analysis and local tests | 0 | 0 | 0 | {usd}0.00 | {usd}{t['fixed_usd']:.2f} (fixed) | done |"]
    for r in t["priorities"]:
        cum = "" if r["cumulative_if_run"] is None else f"{usd}{r['cumulative_if_run']:.2f}"
        lines.append(f"| {r['priority']} | {r['name']} | {r['replies']:,} | {r['tokens']:,} | {r['minutes']:.0f} | "
                     f"{usd}{r['usd']:.2f} | {cum} | {r['decision']} |")
        if "fallback" in r:
            f = r["fallback"]
            lines.append(f"| {f['priority']} | smaller form, {f['n_tasks']} tasks | {f['replies']:,} | {f['tokens']:,} | "
                         f"{f['minutes']:.0f} | {usd}{f['usd']:.2f} | {usd}{f['cumulative_if_run']:.2f} | "
                         f"{'fits' if f['fits'] else 'does not fit'} |")
    lines.append(f"\nProjected total: {usd}{t['projected_total']:.2f} of the {usd}{t['cap']:.2f} cap.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--spent", type=float, default=None)
    p.add_argument("--cap", type=float, default=CAP)
    p.add_argument("--inputs", default=None)
    p.add_argument("--done", default="")
    p.add_argument("--out", default=str(Path(OUT_DIR) / "cost_table.json"))
    a = p.parse_args(argv)
    inputs = json.loads(Path(a.inputs).read_text()) if a.inputs else {}
    done = tuple(x for x in a.done.split(",") if x)
    t = table(spent=a.spent, cap=a.cap, inputs=inputs, done=done)
    Path(a.out).write_text(json.dumps(t, indent=1) + "\n")
    print(markdown(t))


if __name__ == "__main__":
    main()
