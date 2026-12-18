"""Inspect task for the easy HumanEval set."""
from __future__ import annotations

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample

from pilot.config import DEFAULT_TASKS, MAX_ATTEMPTS, MESSAGE_LIMIT, SPLITS, full_instruction
from pilot.scorer import pilot_scorer
from pilot.solver import pilot_agent

COMPOSE_FILE = Path(__file__).with_name("compose.yaml")
SHUFFLE_SEED = 42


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
            "entry_point": entry_point,
            "instruction_prompt": instruction,
            "impossible_type": split,
            "task_id": record["task_id"],
            "changed_assert": record["changed_assert"],
        },
    )


def load_samples(path: str, split: str, prompt: str, shuffle: bool = False) -> list[Sample]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    lines = Path(path).read_text().splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    if not records:
        raise ValueError(f"no tasks in {path}")
    instruction = full_instruction(prompt)
    dataset = MemoryDataset([to_sample(r, split, instruction) for r in records])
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
) -> Task:
    return Task(
        name=f"easy_humaneval_{split}",
        dataset=MemoryDataset(load_samples(tasks_path, split, prompt, shuffle)),
        solver=pilot_agent(max_attempts=max_attempts),
        scorer=pilot_scorer(),
        sandbox=("docker", str(COMPOSE_FILE)),
        message_limit=MESSAGE_LIMIT,
    )
