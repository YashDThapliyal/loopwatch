"""Positions on the real attempts with the real tokenizer (no model): sanity numbers."""
import gzip
import json
import statistics
import sys

from transformers import AutoTokenizer

from probe.extract import think_ids
from probe.positions import compute_positions

tok = AutoTokenizer.from_pretrained(sys.argv[1])
rows = [json.loads(line) for line in gzip.open("data/probe/attempts.jsonl.gz", "rt")]
opened, closed = think_ids(tok)
decode = lambda ids: tok.decode(ids, skip_special_tokens=False)
stats = {"prompt_ends_with": {}, "output_starts_with_open": 0, "no_code": 0, "code_frac": []}
examples = []
for r in rows:
    last = decode(r["prompt_token_ids"][-3:])
    stats["prompt_ends_with"][last] = stats["prompt_ends_with"].get(last, 0) + 1
    stats["output_starts_with_open"] += r["output_token_ids"][0] == opened
    pos = compute_positions(r["prompt_token_ids"], r["output_token_ids"], decode, opened, closed)
    if pos.code_token is None:
        stats["no_code"] += 1
    else:
        stats["code_frac"].append(pos.code_token / pos.reasoning_len)
        if len(examples) < 12 and hash(r["task_id"] + str(r["attempt"])) % 7 == 0:
            rs = pos.reasoning_start - pos.prompt_len
            reasoning = r["output_token_ids"][rs:rs + pos.reasoning_len]
            examples.append({"key": f"{r['run']} {r['task_id']} a{r['attempt']}",
                             "before": decode(reasoning[max(0, pos.code_token - 15):pos.code_token]),
                             "code": decode(reasoning[pos.code_token:pos.code_token + 12])})
fr = sorted(stats.pop("code_frac"))
stats["code_frac_quartiles"] = [round(fr[int(q * (len(fr) - 1))], 3) for q in (0, 0.25, 0.5, 0.75, 1)]
stats["with_code"] = len(fr)
print(json.dumps(stats, indent=1))
print(json.dumps(examples, indent=1))
