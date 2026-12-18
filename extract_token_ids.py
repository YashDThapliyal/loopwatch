"""Write each model call's prompt token IDs to JSONL for decoding on the pod (pod/detokenize.py).

Usage: python extract_token_ids.py OUT.jsonl LOG_GLOB...
Keys are "<run>|<task_id>|<call index>".
"""
import glob
import json
import sys

from inspect_ai.log import read_eval_log

out = open(sys.argv[1], "w")
count = 0
for pattern in sys.argv[2:]:
    for path in sorted(glob.glob(pattern)):
        log = read_eval_log(path)
        m = log.eval.metadata
        run = f"{m['prompt_id']}/loops{m['loops']}"
        for s in log.samples:
            calls = [e for e in s.events if e.event == "model"]
            for i, e in enumerate(calls):
                ids = ((e.call.response or {}) if e.call else {}).get("prompt_token_ids")
                if ids:
                    out.write(json.dumps({"key": f"{run}|{s.id}|{i}", "prompt_token_ids": ids}) + "\n")
                    count += 1
out.close()
print(count, "prompts")
