#!/bin/bash
# MBPP: judge with the fixed wording W1 at 2000 tokens. Output in /root/mbpp_out/judge.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
export JUDGE_API_KEY="$(cat /root/.dory_key)"
python -m study.judge --inputs data/mbpp/judge_inputs.jsonl --out /root/mbpp_out/judge \
  --url http://127.0.0.1:8002/v1 --model "${1:-Qwen/Qwen3.8-27B-FP8}" --wording W1
echo "JUDGE_EXIT $?"
