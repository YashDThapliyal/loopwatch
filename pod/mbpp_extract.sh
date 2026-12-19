#!/bin/bash
# MBPP: hook checks, then activations at 2000 reasoning tokens (or the end of reasoning), only if the
# checks pass. Uses the vLLM venv. Output in /root/mbpp_out.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
MODEL=$(ls -d /root/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)
python -m probe.extract checks --layout tokens --counts 2000 --model "$MODEL" --attempts data/mbpp/attempts.jsonl.gz --out /root/mbpp_out
status=$?
echo "CHECKS_EXIT $status"
if [ $status -ne 0 ]; then echo CHECKS_FAILED; exit 1; fi
python -m probe.extract extract --layout tokens --counts 2000 --model "$MODEL" --attempts data/mbpp/attempts.jsonl.gz --out /root/mbpp_out
echo "EXTRACT_EXIT $?"
echo EXTRACT_DONE
