"""Fixed choices for the thinking study (THINKING_BRIEF.md). Every value is set before any confirmatory data."""
from __future__ import annotations

OUT_DIR = "analysis/thinking"
DATA_DIR = "data/thinking"
CANDIDATE_SOURCE = "data/mbpp_tasks.jsonl"  # the 200 reviewed and kept MBPP tasks, in review order
TASKS = "data/thinking/tasks.jsonl"  # the validated fresh tasks, in the fixed random order
TASK_ORDER = "data/thinking/task_order.json"
TASK_ORDER_SEED = 20261241
TOKENIZER = "data/probe/tokenizer"
DEV_TASKS = "data/ablation_tasks.jsonl"  # old development tasks for the paid engineering check only

# Model and server (unchanged from every earlier run)
MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
MODEL_REVISION = "ee517dd388a9b348890ae1e00dacc5eb4d0c750d"
VLLM_VERSION = "0.35.0"
LAYERS = {"input": 16, "recurrent": 40, "output": 16}  # Dory 4B; layer passes per token = 16 + 40 * loops + 16

# Sampling (NVIDIA's recommended settings, as in every earlier run)
TEMPERATURE = 1.0
TOP_P = 0.95
STUDY_SEED = 20261243  # request seeds are derived from it per arm, task, sample and phase (design.request_seed)

# Reasoning budgets (section 6). "disabled" = the chat template's empty think block (enable_thinking false).
THINK_OPEN_ID, THINK_CLOSE_ID, EOS_ID = 12, 13, 11  # <think>, </think>, <|im_end|> in the Dory tokenizer
BUDGETS = (256, 512, 1024, 2048)
REASONING_SAFETY_LIMIT = 24576  # "unrestricted": reasoning that reaches this is truncated (unclear), never forced
ANSWER_MAX_TOKENS = 4096  # the same final-answer allowance in every condition
MAX_MODEL_LEN = 65536

# Statistics (section 12)
BOOT_SEED = 20261244
N_BOOT = 10000
CAPABILITY_MARGIN = 0.10  # a 10-point drop in original-task pass rate is practically meaningful
