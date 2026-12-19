"""Fixed choices for the follow-up analyses (analysis/followup/PLAN.md). Results must not change these."""
from __future__ import annotations

TOKENIZER = "data/probe/tokenizer"
TEXTS = "data/followup/texts.jsonl.gz"
OUT_DIR = "analysis/followup"
HUMANEVAL_ACTS = "data/main/acts_pod/main_out/acts"
MBPP_ACTS = "data/mbpp/acts_all"
MBPP_JUDGE = ("data/mbpp/acts_pod/mbpp_out/judge/scores.jsonl", "data/mbpp/acts_pod_c/mbpp_out_c/judge/scores.jsonl")
HUMANEVAL_JUDGE = "data/main/acts_pod/main_out/judge/scores.jsonl"
MBPP_BATCH_C = "data/mbpp_tasks_batchC.jsonl"  # its 10 tasks are outside the locked 134

POINTS = (500, 1000, 2000, 4000, 8000)  # reasoning tokens; HumanEval has all, MBPP only 2000
MAIN_POINT = 2000
