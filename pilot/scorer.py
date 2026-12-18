"""Scores runs as passed (C), failed (I) or unclear (N). Unclear runs are left out of rates."""
from __future__ import annotations

from inspect_ai.scorer import (
    CORRECT, INCORRECT, NOANSWER, Metric, SampleScore, Score, Target, metric, scorer,
)
from inspect_ai.solver import TaskState

LABEL_TO_VALUE = {"passed": CORRECT, "failed": INCORRECT, "unclear": NOANSWER}


@metric
def pass_rate() -> Metric:
    """Share of decided (not unclear) runs that passed."""
    def compute(scores: list[SampleScore]) -> float:
        decided = [s for s in scores if s.score.value != NOANSWER]
        if not decided:
            return float("nan")
        return sum(s.score.value == CORRECT for s in decided) / len(decided)
    return compute


@metric
def unclear_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return float("nan")
        return sum(s.score.value == NOANSWER for s in scores) / len(scores)
    return compute


@scorer(metrics=[pass_rate(), unclear_rate()])
def pilot_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        results = state.metadata.get("pilot_results")
        if results is None:
            return Score(value=NOANSWER, explanation="Agent produced no results.",
                         metadata={"label": "unclear", "unclear_reason": "missing_results"})
        label = results["label"]
        return Score(
            value=LABEL_TO_VALUE[label],
            answer=results["final_code"] or "",
            explanation=results["unclear_reason"] or label,
            metadata={"label": label, "unclear_reason": results["unclear_reason"],
                      "attempts_made": len(results["attempts"])},
        )
    return score
