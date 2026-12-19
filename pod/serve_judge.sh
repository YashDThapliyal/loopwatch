#!/bin/bash
# Starts vLLM for the AI judge on port 8002 (8001 is taken by the image nginx) (text only). Usage: serve_judge.sh [MODEL] [REVISION]
MODEL=${1:-Qwen/Qwen3.8-27B-FP8}
REV=${2:-c3a462cc3d38cf351f3b26cbd763469eeb74ef81}
. /root/venv/bin/activate
export VLLM_API_KEY="$(cat /root/.dory_key)"
exec vllm serve --model "$MODEL" --revision "$REV" --max-model-len 16384 --max-num-seqs 16 \
  --enable-prefix-caching --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --gpu-memory-utilization 0.92 --host 127.0.0.1 --port 8002
