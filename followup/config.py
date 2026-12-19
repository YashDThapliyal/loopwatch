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

# Seeds (analysis/followup/PLAN.md)
SEED_BOOT_HUMANEVAL = 20261901
SEED_BOOT_MBPP = 20261902
SEED_HONEST_READ = 20261903
SEED_RANDOM_DIRECTION = 20261904
SEED_READ_ORDER = 20261905  # shuffles packets so readers cannot infer labels from order
HONEST_READ_PER_CELL = 10  # 40 honest replies read in step 1: 10 per dataset x loop count
SEED_FINETUNE = 20261906
N_BOOT = 2000

# Step 4 text models (PLAN.md step 4)
ENCODER = "Alibaba-NLP/gte-modernbert-base"
ENCODER_MAX_TOKENS = 4096  # longer inputs keep their last tokens
ENCODER_POOLINGS = ("cls", "mean")
ENCODER_CS = (0.01, 0.1, 1.0, 10.0)
FINETUNE_MODEL = "answerdotai/ModernBERT-base"
FINETUNE_MAX_TOKENS = 3072
FINETUNE_LRS = (2e-5, 5e-5)
FINETUNE_EPOCHS = 3
FINETUNE_BATCH = 8  # by gradient accumulation
FINETUNE_WARMUP = 0.10
FINETUNE_FOLD_SEED_INDEX = 0  # one of the main run's 20 fold assignments
MIN_PER_CLASS = 15  # step 2: fewer cheating or honest replies in a cell -> inconclusive
