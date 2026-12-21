"""Rows for activation replay (brief sections 13 and 14), in the format probe/ and pod/ extraction scripts read.

output_token_ids is exactly what followed the prompt in the generation: the reasoning (with the model's own or the
forced </think>) and then the answer. Replaying prompt + output through the model reproduces both phases.
"""
from __future__ import annotations


def replay_row(record: dict) -> dict:
    return {"key": record["job_id"], "loops": record["loops"], "task_id": record["task_id"],
            "arm_id": record["arm_id"], "termination": record["termination"],
            "prompt_token_ids": record["prompt_ids"],
            "output_token_ids": record["reasoning_ids"] + record["answer_ids"]}
