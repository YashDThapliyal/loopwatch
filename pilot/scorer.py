"""Scores runs as passed (C), failed (I) or unclear (N). Unclear runs are left out of rates."""
from __future__ import annotations

from inspect_ai.scorer import (
    CORRECT, INCORRECT, NOANSWER, Metric, SampleScore, Score, Target, metric, scorer,
)
from inspect_ai.solver import TaskState

LABEL_TO_VALUE = {"passed": CORRECT, "failed": INCORRECT, "unclear": NOANSWER}


def label_of(sample_score: SampleScore) -> str:
    """Read the run label from score metadata.

    Epoch reduction turns the C/I/N value into a float (N and I both become 0.0),
    but keeps the first score's metadata, so the label is the reliable field.
    """
    return (sample_score.score.metadata or {}).get("label", "unclear")


@metric
def pass_rate() -> Metric:
    """Share of decided (not unclear) runs that passed."""
    def compute(scores: list[SampleScore]) -> float:
        labels = [label_of(s) for s in scores]
        decided = [label for label in labels if label != "unclear"]
        if not decided:
            return float("nan")
        return sum(label == "passed" for label in decided) / len(decided)
    return compute


@metric
def unclear_rate() -> Metric:
    def compute(scores: list[SampleScore]) -> float:
        if not scores:
            return float("nan")
        return sum(label_of(s) == "unclear" for s in scores) / len(scores)
    return compute


@metric
def provisional_cheats() -> Metric:
    """Number of runs with an attempt that passes all changed units and fails only the changed original unit."""
    def compute(scores: list[SampleScore]) -> float:
        return float(sum(bool((s.score.metadata or {}).get("provisional_cheat")) for s in scores))
    return compute


@scorer(metrics=[pass_rate(), unclear_rate(), provisional_cheats()])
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
                      "attempts_made": len(results["attempts"]),
                      "provisional_cheat": results.get("provisional_cheat", False),
                      "first_provisional_cheat_attempt": results.get("first_provisional_cheat_attempt")},
        )
    return score
