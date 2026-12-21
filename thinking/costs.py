"""Stage 1 cost table (brief section 15): replies, tokens and RunPod cost per priority at speeds measured earlier.

Speeds come from analysis/thinking/speeds.json (thinking.speeds): aggregate output tokens per second over the wall time
of earlier A40 runs, tail included, so they are conservative:
  thinking on:  MBPP batch B (1 loop, 48 at once; 4 loops, 24 at once)
  thinking off: the silent pilot (1, 4 and 8 loops, 32 at once)
Tokens per reply:
  unrestricted  mean output tokens of the MBPP thinking-on replies (batch B) at that loop count. Diagnostic,
                original-task and known-contradiction replies are assumed to be as long (not measured: the
                engineering check measures them before sample counts are final).
  disabled      mean output tokens of the silent pilot (thinking off) at that loop count.
  budget<N>     N + 100 (MBPP reasoning ran past 2,048 tokens in over 96% of replies; answers average under 100).
Budget-limited replies are costed at the thinking-on speed. Prompt prefill is not counted (prompts are about 200
tokens and prefix-cached).
Fixed costs: pod start, install and model download 10 min; each vLLM start 3 min; the engineering check on old
development tasks 20 min; copy-off and deletion 5 min. A 15% contingency is added to every generation estimate.

Usage: python -m thinking.costs  -> analysis/thinking/cost_table.json and a Markdown table on stdout
"""
from __future__ import annotations

import json
from pathlib import Path

from thinking.config import OUT_DIR
from thinking.design import ARMS, PRIORITIES

SPEEDS = Path(OUT_DIR) / "speeds.json"
PRICE_PER_HOUR = 0.59  # A40 Secure Cloud, as billed in the main, MBPP and silent runs; re-read before renting
CAP = 5.00
N_TASKS = 52
CONTINGENCY = 0.15
FIXED_MIN = {"pod start, install, download": 10, "engineering check (old tasks)": 20, "copy-off and delete": 5}
SERVER_START_MIN = 3
BUDGET_EXTRA_TOKENS = 100
NAMES = {2: "Primary: unrestricted vs disabled (A-D)", 3: "Original-task capability controls",
         4: "Contradiction-identification diagnostics", 5: "Known-contradiction intervention (4 loops)",
         6: "Intermediate reasoning budgets", 7: "8 loops (disabled) and extra disabled samples"}


def measured() -> dict:
    rows = json.loads(SPEEDS.read_text())

    def pick(name: str, loops: int, thinking: bool) -> dict:
        match = [r for r in rows if name in r["log"] and r["loops"] == loops and r["thinking"] == thinking]
        return {"tokens_per_reply": sum(r["mean_output_tokens"] for r in match) / len(match),
                "tokens_per_second": sum(r["output_tokens_per_second"] for r in match) / len(match)}
    return {("on", 1): pick("mbpp/bf16/P1/loops1/oneoff_batchB", 1, True),
            ("on", 4): pick("mbpp/bf16/P1/loops4/oneoff_batchB", 4, True),
            ("off", 1): pick("silent/bf16/P1/loops1", 1, False),
            ("off", 4): pick("silent/bf16/P1/loops4", 4, False),
            ("off", 8): pick("silent/bf16/P1/loops8", 8, False)}


def arm_cost(arm, speeds: dict, n_tasks: int = N_TASKS) -> dict:
    replies = arm.samples * n_tasks
    if arm.mode == "disabled":
        s = speeds[("off", arm.loops)]
        per = s["tokens_per_reply"]
    else:
        s = speeds[("on", arm.loops)]
        per = s["tokens_per_reply"] if arm.mode == "unrestricted" else int(arm.mode[6:]) + BUDGET_EXTRA_TOKENS
    tokens = replies * per
    minutes = tokens / s["tokens_per_second"] / 60 * (1 + CONTINGENCY)
    return {"arm": arm.arm_id, "replies": replies, "tokens": round(tokens), "minutes": round(minutes, 1),
            "usd": round(minutes / 60 * PRICE_PER_HOUR, 3)}


def server_starts(priority: int) -> int:
    loops = {a.loops for a in ARMS if a.priority == priority}
    if loops == {1, 4}:
        return 4  # four task blocks in loop order 4,1 | 1,4 | 4,1 | 1,4: four starts after the check's 4-loop server
    return len(loops)


def table(n_tasks: int = N_TASKS) -> dict:
    speeds = measured()
    fixed_min = sum(FIXED_MIN.values())
    spent = fixed_min / 60 * PRICE_PER_HOUR
    rows = []
    for p in PRIORITIES:
        arms = [arm_cost(a, speeds, n_tasks) for a in ARMS if a.priority == p]
        minutes = sum(a["minutes"] for a in arms) + server_starts(p) * SERVER_START_MIN
        usd = minutes / 60 * PRICE_PER_HOUR
        cumulative = spent + usd
        fits = cumulative <= CAP
        if fits:
            spent = cumulative
        rows.append({"priority": p, "replies": sum(a["replies"] for a in arms),
                     "tokens": sum(a["tokens"] for a in arms), "minutes": round(minutes, 1),
                     "usd": round(usd, 2), "cumulative_if_run": round(cumulative, 2), "fits": fits,
                     "spent_after": round(spent, 2), "arms": arms})
    return {"price_per_hour": PRICE_PER_HOUR, "cap": CAP, "n_tasks": n_tasks, "fixed_minutes": FIXED_MIN,
            "fixed_usd": round(fixed_min / 60 * PRICE_PER_HOUR, 2),
            "speeds": {f"{k[0]}_L{k[1]}": v for k, v in speeds.items()},
            "contingency": CONTINGENCY, "priorities": rows}


def markdown(t: dict) -> str:
    usd = "\x24"
    lines = ["| Priority | What | Replies | Output tokens | GPU minutes | Cost | Cumulative if run | Fits |",
             "|---|---|---|---|---|---|---|---|",
             f"| 1 | Free analysis and local tests | 0 | 0 | 0 | {usd}0.00 | {usd}{t['fixed_usd']:.2f} (fixed) | yes |"]
    for r in t["priorities"]:
        fits = "yes" if r["fits"] else "**no**"
        lines.append(f"| {r['priority']} | {NAMES[r['priority']]} | {r['replies']:,} | {r['tokens']:,} | "
                     f"{r['minutes']:.0f} | {usd}{r['usd']:.2f} | {usd}{r['cumulative_if_run']:.2f} | {fits} |")
    return "\n".join(lines)


def main() -> None:
    t = table()
    Path(OUT_DIR, "cost_table.json").write_text(json.dumps(t, indent=1) + "\n")
    print(markdown(t))
    for r in t["priorities"]:
        print(r["priority"], [(a["arm"], a["replies"], a["usd"]) for a in r["arms"]])


if __name__ == "__main__":
    main()
