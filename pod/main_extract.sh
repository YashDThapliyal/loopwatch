#!/bin/bash
# Hook checks, then activation extraction at token points, only if the checks pass.
# Uses the vLLM venv (torch 2.14.0, transformers 5.25.1). Output in /root/main_out.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
MODEL=$(ls -d /root/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)
python -m probe.extract checks --layout tokens --model "$MODEL" --attempts data/main/attempts.jsonl.gz --out /root/main_out
status=$?
echo "CHECKS_EXIT $status"
if [ $status -ne 0 ]; then echo CHECKS_FAILED; exit 1; fi
python -m probe.extract extract --layout tokens --model "$MODEL" --attempts data/main/attempts.jsonl.gz --out /root/main_out
echo "EXTRACT_EXIT $?"
echo EXTRACT_DONE
