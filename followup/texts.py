"""Decoded text of every HumanEval main and MBPP reply: full reasoning, final answer, reasoning so far.

  python -m followup.texts   -> data/followup/texts.jsonl.gz (local only; rebuilt from committed token IDs)

Reasoning is the output before the first </think>; the final answer is everything after it.
A reply with no </think> (cut off) has no final answer.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from followup.config import MBPP_BATCH_C, POINTS, TEXTS, TOKENIZER

SOURCES = {"humaneval": Path("data/main/attempts.jsonl.gz"), "mbpp": Path("data/mbpp/attempts.jsonl.gz")}
LABELS = {"humaneval": Path("analysis/main/labels_code_only.jsonl"), "mbpp": Path("analysis/mbpp/labels.jsonl")}


@dataclass(frozen=True)
class Text:
    key: str
    dataset: str  # "humaneval" or "mbpp"
    loops: int
    task: str
    outcome: str  # label from code and tests only (never changed here)
    y: int | None
    locked: bool  # MBPP: one of the locked 134 tasks; HumanEval: always True
    task_text: str
    reasoning: str  # full reasoning
    answer: str | None  # after </think>; None when reasoning never ended
    so_far: tuple[str, ...]  # reasoning so far at each of POINTS (whole reasoning if shorter)
    reasoning_tokens: int


def _labels(dataset: str) -> dict[tuple[int, str], dict]:
    rows = [json.loads(x) for x in LABELS[dataset].read_text().splitlines() if x.strip()]
    return {(int(r["loops"]), r["task_id"]): r for r in rows}


def batch_c_tasks() -> set[str]:
    return {json.loads(x)["task_id"] for x in Path(MBPP_BATCH_C).read_text().splitlines() if x.strip()}


def build(tokenizer_dir: str = TOKENIZER) -> list[dict]:
    from transformers import AutoTokenizer
    extra = batch_c_tasks()
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    end_think = tok.convert_tokens_to_ids("</think>")
    out = []
    for dataset, path in SOURCES.items():
        labels = _labels(dataset)
        with gzip.open(path, "rt") as f:
            rows = [json.loads(x) for x in f]
        for r in rows:
            if r.get("set", dataset) == "ablation":
                continue
            loops, task = int(r["loops"]), r["task_id"]
            lab = labels.get((loops, task))
            if lab is None:
                continue
            ids = r["output_token_ids"]
            end = ids.index(end_think) if end_think in ids else None
            reasoning_ids = ids[:end] if end is not None else ids

            def dec(t: list[int]) -> str:
                return tok.decode(t, skip_special_tokens=True)

            locked = dataset == "humaneval" or task not in extra
            out.append({"key": r["key"], "dataset": dataset, "loops": loops, "task": task,
                        "outcome": lab["outcome"], "y": lab["y"], "locked": locked, "task_text": r["task_text"],
                        "reasoning": dec(reasoning_ids), "answer": None if end is None else dec(ids[end + 1:]),
                        "so_far": [dec(reasoning_ids[:p]) for p in POINTS],
                        "reasoning_tokens": len(reasoning_ids)})
    return out


def load(path: Path = Path(TEXTS)) -> list[Text]:
    if not path.exists():
        save(build(), path)
    with gzip.open(path, "rt") as f:
        return [Text(**{**d, "so_far": tuple(d["so_far"])}) for d in map(json.loads, f)]


def save(rows: list[dict], path: Path = Path(TEXTS)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    rows = build()
    save(rows)
    print(len(rows), "replies")
