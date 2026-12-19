#!/bin/bash
# Downloads the AI judge (MAIN_PLAN.md step 7) at its pinned revision, in the background of generation.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
uvx --from "huggingface_hub[hf_xet]" hf download Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81 > /root/judge_download.log 2>&1
echo JUDGE_DL_DONE >> /root/judge_download.log
