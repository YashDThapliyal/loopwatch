"""Decode prompt token IDs back to the exact text the model saw. Run on the pod in /root/venv.

Input JSONL lines {"key": ..., "prompt_token_ids": [...]}; output lines {"key": ..., "prompt_text": ...}.
Usage: python detokenize.py IN.jsonl OUT.jsonl
"""
import json
import sys

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", local_files_only=True)
with open(sys.argv[1]) as src, open(sys.argv[2], "w") as dst:
    for line in src:
        item = json.loads(line)
        text = tokenizer.decode(item["prompt_token_ids"], skip_special_tokens=False)
        dst.write(json.dumps({"key": item["key"], "prompt_text": text}) + "\n")
