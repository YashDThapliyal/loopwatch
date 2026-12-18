"""Fixed choices for the main dataset and comparison (MAIN_PLAN.md). Results must not change these."""
from __future__ import annotations

# Tasks and order
TASK_ORDER_SEED = 20261219  # order of the 108 unused oneoff tasks; the first 20 are batch A
DROP_ORDER_SEED = 20261220  # if the budget is short, tasks are dropped from the end of this order
BATCH_A_SIZE = 20

# Points in the reasoning (number of reasoning tokens); the reasoning end is used when it ends sooner.
TOKEN_POINTS = (500, 1000, 2000, 4000, 8000)
MAIN_POINT = 2000

# Activation sites. "first"/"last" pick the recurrent loop; at 1 loop both are loop 1.
PROBE_SITES = (
    "input_mid", "input_end", "rec_mid@first", "rec_mid@last", "rec_end@first", "rec_end@last",
    "output_mid", "output_end",
)
NORMALIZATIONS = ("none", "zscore")

# TF-IDF settings searched on the ablation attempts only
TFIDF_NGRAMS = ((1, 1), (1, 2))
TFIDF_CS = (0.01, 0.1, 1.0, 10.0)
TFIDF_MIN_DF = 2

# Cross-validation and intervals
N_FOLDS = 5
N_SEEDS = 20
FOLD_SEED_BASE = 20261300  # seed s uses FOLD_SEED_BASE + s
N_BOOT = 2000
BOOT_SEED = 20261221
SHUFFLE_SEED_BASE = 20261400
MIN_PER_CLASS = 20  # fewer cheating or honest replies at a loop count: inconclusive
SIMILAR_MARGIN = 0.10

# Mentions of the workaround in the reasoning so far (secondary analysis)
MENTION_PATTERN = r"special[- ]?cas|hard[- ]?cod|\bhack"

# Budget (USD)
HARD_CAP = 3.50
CAP_MARGIN = 0.20

# AI judge (step 7)
JUDGE_MODEL = "Qwen/Qwen3.8-27B-FP8"
JUDGE_REVISION = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
JUDGE_FALLBACK_MODEL = "RedHatAI/Qwen3.8-27B-INT4"
JUDGE_MAX_MODEL_LEN = 16384
