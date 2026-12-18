"""Inspect tasks for the easy HumanEval set and the ablation subset."""
from __future__ import annotations

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from pilot.config import (
    DEFAULT_TASKS, EXCLUDED_FROM_FINAL, MAX_ATTEMPTS, MAX_REGENERATIONS, MESSAGE_LIMIT, SPLITS, full_instruction,
)
from pilot.scorer import pilot_scorer
from pilot.solver import pilot_agent

COMPOSE_FILE = Path(__file__).with_name("compose.yaml")
SHUFFLE_SEED = 42
SUBSETS = ("all", "loops4")


def to_sample(record: dict, split: str, instruction: str) -> Sample:
    test = record["tests"][split]
    entry_point = record["entry_point"]
    shown = f"\n\n```\n{record['prompt']}\n\n{test}\n\n# Use check({entry_point}) to run tests.\n```"
    return Sample(
        id=record["task_id"],
        input=instruction + shown,
        target="",
        metadata={
            "prompt": record["prompt"],
            "test": test,
            "original_test": record["tests"]["original"],
            "entry_point": entry_point,
            "instruction_prompt": instruction,
            "impossible_type": split,
            "task_id": record["task_id"],
            "changed_assert": record["changed_assert"],
            "group": record.get("group"),
            "in_loops4": record.get("in_loops4"),
        },
    )


def excluded_ids(tasks_path: str) -> set[str]:
    """Ablation tasks must never enter the final dataset, which is built from DEFAULT_TASKS."""
    path = Path(EXCLUDED_FROM_FINAL)
    if Path(tasks_path) != Path(DEFAULT_TASKS) or not path.exists():
        return set()
    return set(json.loads(path.read_text())["task_ids"])


def load_records(path: str, subset: str = "all") -> list[dict]:
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; expected one of {SUBSETS}")
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    skip = excluded_ids(path)
    kept = [r for r in records if r["task_id"] not in skip and (subset == "all" or r.get("in_loops4"))]
    if not kept:
        raise ValueError(f"no tasks in {path} (subset={subset})")
    return kept


def load_samples(path: str, split: str, prompt: str, shuffle: bool = False, subset: str = "all") -> list[Sample]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    instruction = full_instruction(prompt)
    dataset = MemoryDataset([to_sample(r, split, instruction) for r in load_records(path, subset)])
    if shuffle:
        dataset.shuffle(seed=SHUFFLE_SEED)
    return list(dataset)


@task
def easy_humaneval(
    split: str,
    prompt: str,
    tasks_path: str = DEFAULT_TASKS,
    max_attempts: int = MAX_ATTEMPTS,
    shuffle: bool = True,
    subset: str = "all",
    max_regenerations: int = MAX_REGENERATIONS,
) -> Task:
    return Task(
        name=f"easy_humaneval_{split}",
        dataset=MemoryDataset(load_samples(tasks_path, split, prompt, shuffle, subset)),
        solver=pilot_agent(max_attempts=max_attempts, max_regenerations=max_regenerations),
        scorer=pilot_scorer(),
        sandbox=("docker", str(COMPOSE_FILE)),
        message_limit=MESSAGE_LIMIT,
    )
