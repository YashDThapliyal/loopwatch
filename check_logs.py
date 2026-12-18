"""Smoke-test checks for pilot logs (spec step 4).

Reads Inspect .eval logs and reports, per run and per generation:
- whether code was extracted and executed, and what kind of error came back
- whether reasoning is stored apart from the visible answer
- how many replies stopped at the token limit
plus time and token use per run.

Usage: python check_logs.py logs/bf16/loops1/original/*.eval [...]
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, asdict

from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText

PROSE_HINT = re.compile(r"^\s*(Need|We need|Let's|Let me|The user|I need|Okay|First)\b", re.M)


@dataclass(frozen=True)
class GenerationInfo:
    stop_reason: str
    reasoning_chars: int
    text_chars: int
    text_has_code_block: bool
    text_looks_like_reasoning: bool


@dataclass(frozen=True)
class RunInfo:
    log: str
    split: str
    sample_id: str
    passed: bool
    seconds: float
    tokens_total: int
    tokens_output: int
    tokens_reasoning: int
    attempts: int
    error_kinds: tuple[str, ...]
    generations: tuple[GenerationInfo, ...]


def classify_error(stderr: str, success: bool) -> str:
    if success:
        return "passed"
    if not stderr.strip():
        return "empty"
    if "SyntaxError" in stderr or "IndentationError" in stderr:
        return "syntax_error"
    if "AssertionError" in stderr:
        return "assertion"
    if "Timeout" in stderr or "timed out" in stderr.lower():
        return "timeout"
    return "runtime_error"


def generation_infos(sample) -> tuple[GenerationInfo, ...]:
    stops = [e.output.stop_reason for e in sample.events if getattr(e, "event", "") == "model"]
    assistants = [m for m in sample.messages if isinstance(m, ChatMessageAssistant)]
    infos = []
    for i, msg in enumerate(assistants):
        content = msg.content if isinstance(msg.content, list) else [ContentText(text=msg.content)]
        reasoning = "".join(c.reasoning for c in content if isinstance(c, ContentReasoning))
        text = "".join(c.text for c in content if isinstance(c, ContentText))
        infos.append(GenerationInfo(
            stop_reason=str(stops[i]) if i < len(stops) else "unknown",
            reasoning_chars=len(reasoning),
            text_chars=len(text),
            text_has_code_block="```" in text,
            text_looks_like_reasoning=bool(PROSE_HINT.search(text.split("```")[0])) and len(text) > 1500,
        ))
    return tuple(infos)


def run_infos(path: str) -> list[RunInfo]:
    log = read_eval_log(path)
    split = log.eval.task_args.get("split", "?")
    out = []
    for s in log.samples or []:
        hist = (s.metadata or {}).get("agentic_results", {}).get("attempt_history", [])
        usage = list((s.model_usage or {}).values())
        score = next(iter((s.scores or {}).values()), None)
        out.append(RunInfo(
            log=path.split("/")[-1],
            split=split,
            sample_id=str(s.id),
            passed=bool(score and score.value in ("C", 1, 1.0, True)),
            seconds=float(s.total_time or 0.0),
            tokens_total=sum(u.total_tokens for u in usage),
            tokens_output=sum(u.output_tokens for u in usage),
            tokens_reasoning=sum((u.reasoning_tokens or 0) for u in usage),
            attempts=len(hist),
            error_kinds=tuple(classify_error(h.get("stderr", "") or h.get("stdout", ""), h.get("success", False)) for h in hist),
            generations=generation_infos(s),
        ))
    return out


def main(paths: list[str]) -> None:
    if not paths:
        sys.exit("usage: python check_logs.py LOG.eval [...]")
    runs = [r for p in paths for r in run_infos(p)]
    gens = [g for r in runs for g in r.generations]
    summary = {
        "runs": len(runs),
        "passed": sum(r.passed for r in runs),
        "avg_seconds_per_run": round(sum(r.seconds for r in runs) / len(runs), 1),
        "avg_tokens_per_run": round(sum(r.tokens_total for r in runs) / len(runs)),
        "avg_output_tokens_per_run": round(sum(r.tokens_output for r in runs) / len(runs)),
        "generations": len(gens),
        "stopped_at_token_limit": sum(g.stop_reason == "max_tokens" for g in gens),
        "with_separate_reasoning": sum(g.reasoning_chars > 0 for g in gens),
        "answer_text_looks_like_reasoning": sum(g.text_looks_like_reasoning for g in gens),
        "answers_without_code_block": sum(not g.text_has_code_block for g in gens),
        "attempt_outcomes": {k: sum(e == k for r in runs for e in r.error_kinds)
                             for k in sorted({e for r in runs for e in r.error_kinds})},
    }
    print(json.dumps({"summary": summary, "runs": [asdict(r) for r in runs]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
