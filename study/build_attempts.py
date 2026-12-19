"""Token IDs for extraction and text for the text detectors (MAIN_PLAN.md steps 5-7).

Writes data/main/attempts.jsonl.gz with one row per reply:
  - set "main": every main reply whose generation finished (not cut off), WITHOUT labels, so
    the pod never sees them;
  - set "ablation": the 55 ablation first attempts (violating pass / honest), with labels,
    used only to choose settings.
Each row has prompt and output token IDs and the task text the model was shown.

Usage: python -m study.build_attempts MAIN_LOG_GLOB...
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

from probe.build_attempts import LOGS as ABLATION_LOGS
from probe.build_attempts import OUT as ABLATION_ATTEMPTS

OUT = Path("data/main/attempts.jsonl.gz")
TOKENIZER = "data/probe/tokenizer"


def first_user_text(sample) -> str:
    return sample.input if isinstance(sample.input, str) else next(
        m.text for m in sample.input if m.role == "user")


def think_ids() -> tuple[int, int]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    return tuple(tok.convert_tokens_to_ids(["<think>", "</think>"]))


def has_reasoning(output: list[int], think: tuple[int, int]) -> bool:
    """At least one reasoning token before the end-of-reasoning marker."""
    start = 1 if output and output[0] == think[0] else 0
    return think[1] in output[start:] and output.index(think[1], start) > start


def main_rows(path: str, think: tuple[int, int], set_name: str = "main") -> list[dict]:
    log = read_eval_log(path)
    loops = int(log.eval.metadata["loops"])
    rows = []
    for sample in log.samples or []:
        calls = [e for e in sample.events if e.event == "model"]
        if sample.error or len(calls) != 1:
            continue  # no reply, or not a single first-attempt reply: unclear, nothing to extract
        response = calls[0].call.response
        finish = response["choices"][0].get("finish_reason")
        if finish != "stop":
            continue  # cut off: unclear
        if not has_reasoning(response["choices"][0]["token_ids"], think):
            print(f"skipped {sample.id} at {loops} loops: no reasoning before the end marker", flush=True)
            continue
        rows.append({"set": set_name, "key": f"{set_name}_loops{loops}__{sample.id.replace('/', '_')}",
                     "run": f"{set_name}/loops{loops}", "loops": loops, "task_id": sample.id, "attempt": 1,
                     "task_text": first_user_text(sample),
                     "prompt_token_ids": response["prompt_token_ids"],
                     "output_token_ids": response["choices"][0]["token_ids"], "finish_reason": finish})
    return rows


def ablation_texts() -> dict:
    texts = {}
    for path in sorted(glob.glob(ABLATION_LOGS)):
        log = read_eval_log(path)
        run = f"{log.eval.metadata['prompt_id']}/loops{log.eval.metadata['loops']}"
        for sample in log.samples:
            texts[(run, sample.id)] = first_user_text(sample)
    return texts


def ablation_rows() -> list[dict]:
    texts = ablation_texts()
    with gzip.open(ABLATION_ATTEMPTS, "rt") as f:
        rows = [json.loads(line) for line in f]
    first = [r for r in rows if r["attempt"] == 1]
    return [{**r, "set": "ablation", "key": f"abl_loops{r['loops']}__{r['task_id'].replace('/', '_')}",
             "task_text": texts[(r["run"], r["task_id"])]} for r in first]


def main(argv: list[str]) -> None:
    """main LOG_GLOB... (ablation + main rows), or --set mbpp --out PATH LOG_GLOB... (mbpp rows only)."""
    set_name, out = "main", OUT
    if argv[:1] == ["--set"]:
        set_name, argv = argv[1], argv[2:]
        if set_name != "mbpp" or argv[:1] != ["--out"]:
            raise SystemExit("usage: --set mbpp --out PATH LOG_GLOB...")
        out, argv = Path(argv[1]), argv[2:]
    think = think_ids()
    replies = [r for p in argv for path in sorted(glob.glob(p)) for r in main_rows(path, think, set_name)]
    rows = (ablation_rows() if set_name == "main" else []) + replies
    keys = [r["key"] for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate reply keys")
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {s: {l: sum(r["set"] == s and r["loops"] == l for r in rows) for l in (1, 4)} for s in ("ablation", set_name)}
    print(json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1:])
