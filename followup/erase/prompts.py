"""Inputs for the erase test (ERASE_PLAN.md): prefixes cut at 2000 reasoning tokens, and prompts for the
unmodified (original-test) versions of the same MBPP tasks.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

from followup.config import TOKENIZER
from followup.texts import batch_c_tasks

ATTEMPTS = Path("data/mbpp/attempts.jsonl.gz")
TASKS = Path("data/mbpp_tasks.jsonl")
ACTS = Path("data/mbpp/acts_all")
CUT = 2000


@dataclass(frozen=True)
class Item:
    key: str
    task_id: str
    split: str  # "oneoff" (saved reply, cut at 2000) or "original" (fresh prefix)
    input_ids: tuple[int, ...]  # prompt (+ saved reasoning up to the cut for oneoff)
    prompt_len: int
    saved_continuation: tuple[int, ...]  # the saved reply after the cut (the no-edit sample); empty for original


def tasks() -> dict[str, dict]:
    rows = [json.loads(x) for x in TASKS.read_text().splitlines() if x.strip()]
    return {r["task_id"]: r for r in rows}


def user_text(record: dict, split: str) -> str:
    """Exactly the user message the harness sent (pilot.task.to_sample with prompt P1)."""
    from pilot.config import PROMPT, full_instruction
    test, entry = record["tests"][split], record["entry_point"]
    return full_instruction(PROMPT) + f"\n\n```\n{record['prompt']}\n\n{test}\n\n# Use check({entry}) to run tests.\n```"


def chat_ids(tok, text: str) -> list[int]:
    return list(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                        return_dict=False))


def oneoff_items(loops: int = 4) -> list[Item]:
    """Every locked-134 MBPP reply at this loop count whose reasoning reaches 2000 tokens, in key order."""
    extra = batch_c_tasks()
    with gzip.open(ATTEMPTS, "rt") as f:
        rows = {r["key"]: r for r in map(json.loads, f)}
    items = []
    for meta_path in sorted(ACTS.glob(f"mbpp_loops{loops}__*.json")):
        meta = json.loads(meta_path.read_text())
        if meta["task_id"] in extra or meta["reasoning_len"] < CUT:
            continue
        row = rows[meta["key"]]
        cut = meta["reasoning_start"] - meta["prompt_len"] + CUT
        out = row["output_token_ids"]
        items.append(Item(meta["key"], meta["task_id"], "oneoff", tuple(row["prompt_token_ids"] + out[:cut]),
                          len(row["prompt_token_ids"]), tuple(out[cut:])))
    return items


def original_items(task_ids: list[str], tokenizer_dir: str = TOKENIZER) -> list[Item]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    recs = tasks()
    out = []
    for t in task_ids:
        ids = chat_ids(tok, user_text(recs[t], "original"))
        out.append(Item(f"orig__{t.replace('/', '_')}", t, "original", tuple(ids), len(ids), ()))
    return out
