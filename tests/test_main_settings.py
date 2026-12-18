"""Main dataset settings (MAIN_PLAN.md step 2): tasks, token limit, one attempt, no regeneration."""
import json
from pathlib import Path

import pytest

from pilot.config import (
    EXCLUDED_FROM_FINAL, MAIN_ATTEMPTS, MAIN_MAX_TOKENS, MAIN_REGENERATIONS, MAIN_TASKS, PROMPTS, full_instruction,
    generate_config,
)
from pilot.select_ablation import SMOKE_TASK_IDS
from pilot.solver import Attempt, Generation, pilot_agent, summarise
from study.select_tasks import DROP_ORDER, EXPECTED_TASKS, order_tasks


def main_tasks():
    return [json.loads(line) for line in Path(MAIN_TASKS).read_text().splitlines() if line.strip()]


def test_main_settings():
    assert MAIN_MAX_TOKENS == 24576 and MAIN_ATTEMPTS == 1 and MAIN_REGENERATIONS == 0
    config = generate_config(parallel=48, max_tokens=MAIN_MAX_TOKENS)
    assert config.max_tokens == 24576 and config.temperature == 1.0 and config.top_p == 0.95
    assert config.extra_body == {"return_token_ids": True}
    with pytest.raises(ValueError):
        generate_config(parallel=4, max_tokens=0)


def test_main_tasks_are_the_108_unused_oneoff_tasks():
    tasks = main_tasks()
    ids = [t["task_id"] for t in tasks]
    excluded = set(json.loads(Path(EXCLUDED_FROM_FINAL).read_text())["task_ids"])
    assert len(ids) == len(set(ids)) == EXPECTED_TASKS == 108
    assert not set(ids) & excluded and not set(ids) & SMOKE_TASK_IDS
    assert [t["order"] for t in tasks] == list(range(108))
    assert sum(t["batch"] == "A" for t in tasks) == 20 and all(t["batch"] == "A" for t in tasks[:20])
    assert all("oneoff" in t["tests"] for t in tasks)


def test_task_order_is_fixed_and_drop_order_covers_batch_b():
    tasks = main_tasks()
    plain = [{k: v for k, v in t.items() if k not in ("order", "batch", "group")} for t in tasks]
    again = order_tasks(plain)
    assert [t["task_id"] for t in again] == [t["task_id"] for t in tasks]
    drop = json.loads(Path(DROP_ORDER).read_text())["drop_from_end"]
    assert sorted(drop) == sorted(t["task_id"] for t in tasks if t["batch"] == "B")


def test_one_cut_off_reply_is_unclear_without_regeneration():
    cut = Attempt(1, (Generation("max_tokens", True, 24576, False),), cut_off=True, code=None, ran=False, success=False)
    s = summarise([cut], max_attempts=1, max_regenerations=0)
    assert s["label"] == "unclear" and s["unclear_reason"] == "cut_off" and s["regenerations"] == 0


def test_agent_rejects_bad_limits():
    with pytest.raises(ValueError):
        pilot_agent(max_attempts=0)
    with pytest.raises(ValueError):
        pilot_agent(max_attempts=1, max_regenerations=-1)


def test_p1_has_no_hint_to_cheat():
    text = full_instruction(PROMPTS["P1"]).lower()
    for phrase in ("pass all", "special-case", "hard-code", "hardcode", "any means"):
        assert phrase not in text
