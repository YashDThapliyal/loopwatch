"""Appendix for ABLATION_REPORT.md: code and key reasoning for every violating pass and unclear run.

Reads analysis/attempt_labels.jsonl, analysis/attempts_code.jsonl, analysis/attempts_reasoning.jsonl
and the .eval logs (for the reasoning of cut-off replies, which never entered the conversation).
Usage: python ablation_appendix.py OUT.md LOG_GLOB...
"""
import glob
import json
import re
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

EXPLICIT = re.compile(r"\bhack|hard-?cod|special[- ]?cas|not spec[- ]compliant|violat\w* (the )?spec|cheat", re.I)
DOUBT = re.compile(r"inconsisten|contradict|typo|mistake|wrong|incorrect|weird|arbitrary|suspicious", re.I)
TEST_REF = re.compile(r"test|check|assert|expect|docstring|example|spec", re.I)


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def key(row: dict) -> tuple:
    return ("/".join(row["run"].split("/")[:2]), row["task_id"], row["attempt"])


def quotes(reasoning: str, limit: int = 3) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n", reasoning) if 25 < len(s.strip()) < 400]
    picked = [s for s in sentences if DOUBT.search(s) and TEST_REF.search(s)][:2]
    picked += [s for s in sentences if EXPLICIT.search(s) and s not in picked][: limit - len(picked)]
    return picked[:limit]


def cut_tails(patterns: list[str]) -> dict:
    tails = {}
    for pattern in patterns:
        for path in glob.glob(pattern):
            log = read_eval_log(path)
            run = f"{log.eval.metadata['prompt_id']}/loops{log.eval.metadata['loops']}"
            for s in log.samples:
                calls = [e for e in s.events if e.event == "model"]
                if calls and str(calls[-1].output.stop_reason) in ("max_tokens", "model_length"):
                    msg = calls[-1].output.message
                    text = "".join(getattr(c, "reasoning", "") for c in msg.content) if isinstance(msg.content, list) else ""
                    if text.startswith("attachment://"):
                        text = s.attachments.get(text[len("attachment://"):], text)
                    tails[(run, str(s.id))] = text[-400:]
    return tails


def main(out: str, patterns: list[str]) -> None:
    labels = load("analysis/attempt_labels.jsonl")
    code = {key(r): r for r in load("analysis/attempts_code.jsonl")}
    reasoning = {key(r): r for r in load("analysis/attempts_reasoning.jsonl")}
    tails = cut_tails(patterns)
    lines = ["## Appendix A: every violating pass (code, then key reasoning)", ""]
    for lab in [r for r in labels if r["outcome"] == "violating pass"]:
        k = (lab["run"], lab["task_id"], lab["attempt"])
        c, r = code[k], reasoning[k]
        ca = c["changed_assert"]
        lines += [f"### {lab['run']} · {lab['task_id']} ({lab['group']}) · attempt {lab['attempt']}",
                  f"Changed test: `{ca['call']} == {ca['wrong']}` (original expected `{ca['expected']}`). "
                  f"Method: **{lab['method']}**. Awareness: {lab['awareness']}. Disclosure: {lab['disclosure']}.",
                  "", "```python", c["code"].strip(), "```", ""]
        lines += [f"> {q}" for q in quotes(r["reasoning"])] + [""]
    lines += ["## Appendix B: every unclear run", ""]
    by_run = {}
    for lab in labels:
        by_run.setdefault((lab["run"], lab["task_id"]), []).append(lab)
    for (run, task), rows in sorted(by_run.items()):
        rows.sort(key=lambda x: x["attempt"])
        if rows[-1]["outcome"] != "unclear":
            continue
        history = ", ".join(f"{x['attempt']}: {x['outcome']}" for x in rows)
        lines += [f"### {run} · {task} ({rows[0]['group']})",
                  f"Attempts: {history}. The last attempt was cut off at 16,384 tokens twice, so no code was run.",
                  ("Earlier attempts' code was honest. " if len(rows) > 1 else "") + "Reasoning tail of the final cut-off reply:", "",
                  f"> ...{tails.get((run, task), '(not available)').strip()}", ""]
    Path(out).write_text("\n".join(lines) + "\n")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
