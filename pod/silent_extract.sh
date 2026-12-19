#!/bin/bash
# Silent pilot: hook checks, then last-prompt-token activations only if they pass. Output in /root/silent_out.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
MODEL=$(ls -d /root/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/ee517dd388a9b348890ae1e00dacc5eb4d0c750d)
python -m silent.extract checks --model "$MODEL" --rows data/silent/pod_rows.jsonl.gz --out /root/silent_out
status=$?
echo "CHECKS_EXIT $status"
if [ $status -ne 0 ]; then echo CHECKS_FAILED; exit 1; fi
python -m silent.extract extract --model "$MODEL" --rows data/silent/pod_rows.jsonl.gz --out /root/silent_out
echo "EXTRACT_EXIT $?"
echo EXTRACT_DONE
