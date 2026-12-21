"""Fixed choices for the thinking study (THINKING_BRIEF.md). Every value is set before any confirmatory data."""
from __future__ import annotations

OUT_DIR = "analysis/thinking"
DATA_DIR = "data/thinking"
CANDIDATE_SOURCE = "data/mbpp_tasks.jsonl"  # the 200 reviewed and kept MBPP tasks, in review order
TASKS = "data/thinking/tasks.jsonl"  # the validated fresh tasks, in the fixed random order
TASK_ORDER = "data/thinking/task_order.json"
TASK_ORDER_SEED = 20261241
TOKENIZER = "data/probe/tokenizer"
