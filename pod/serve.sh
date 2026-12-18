#!/bin/bash
# Starts vLLM for Dory. Usage: serve.sh <LOOPS> [MAX_NUM_SEQS (default 16)]
LOOPS=${1:?loops}
SEQS=${2:-16}
. /root/venv/bin/activate
export VLLM_API_KEY="$(cat /root/.dory_key)"
exec vllm serve --model nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --hf-overrides "{\"n_recurrent_loops\": $LOOPS, \"recurrent_kv_cache_mode\": \"per_loop\"}" \
  --max-model-len 65536 --max-num-seqs $SEQS \
  --enable-prefix-caching --reasoning-parser nemotron_v3 \
  --host 127.0.0.1 --port 8000