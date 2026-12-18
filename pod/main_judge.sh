#!/bin/bash
# Runs the judge client against the local judge server. Output in /root/main_out/judge.
set -uo pipefail
. /root/venv/bin/activate
cd /root/loopwatch
export JUDGE_API_KEY="$(cat /root/.dory_key)"
python -m study.judge --inputs data/main/judge_inputs.jsonl --out /root/main_out/judge \
  --url http://127.0.0.1:8001/v1 --model "${1:-Qwen/Qwen3.8-27B-FP8}"
echo "JUDGE_EXIT $?"
