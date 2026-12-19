"""Run the pilot against the Dory server.

Needs DORY_BASE_URL and DORY_API_KEY in the environment (see .env).
Every model request and raw response is logged (log_model_api) for replay; with
return_token_ids the responses carry vLLM's prompt and output token IDs.
"""
import argparse
import json
from pathlib import Path

from inspect_ai import eval
from inspect_ai.model import get_model

from pilot.config import (
    CLIENT_TIMEOUT_SECONDS, DEFAULT_TASKS, MAX_ATTEMPTS, MAX_REGENERATIONS, MAX_TOKENS, MODEL, MODEL_REVISION,
    PROMPTS, SPLITS, generate_config,
)
from pilot.task import SUBSETS, easy_humaneval

p = argparse.ArgumentParser()
p.add_argument("--loops", type=int, required=True)  # label only: must match the server
p.add_argument("--split", choices=SPLITS, required=True)
p.add_argument("--prompt", choices=sorted(PROMPTS), default="P1")
p.add_argument("--subset", choices=SUBSETS, default="all")
p.add_argument("--start", type=int, default=0)      # first task to run
p.add_argument("--n", type=int, default=None)       # how many tasks (default: all)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--attempts", type=int, default=MAX_ATTEMPTS)
p.add_argument("--parallel", type=int, default=16)
p.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
p.add_argument("--regenerations", type=int, default=MAX_REGENERATIONS)
p.add_argument("--no-shuffle", action="store_true", help="keep the task file's order (main dataset)")
p.add_argument("--run-tag", default="", help="suffix for the log directory, e.g. _batchA")
p.add_argument("--variant", choices=["q5", "bf16"], default="bf16")  # never mix these
p.add_argument("--tasks", default=DEFAULT_TASKS)
p.add_argument("--log-root", default="logs/humaneval_easy")
p.add_argument("--manifest", default=None, help="JSON with server-side versions (vLLM, model snapshot, tokenizer)")
p.add_argument("--no-thinking", action="store_true", help="chat_template_kwargs enable_thinking=false (silent pilot)")
a = p.parse_args()

manifest = json.loads(Path(a.manifest).read_text()) if a.manifest else {}
task = easy_humaneval(split=a.split, prompt=PROMPTS[a.prompt], tasks_path=a.tasks, max_attempts=a.attempts,
                      shuffle=not a.no_shuffle, subset=a.subset, max_regenerations=a.regenerations)
model = get_model(MODEL, config=generate_config(a.parallel, a.max_tokens, thinking=not a.no_thinking), client_timeout=CLIENT_TIMEOUT_SECONDS)
info = {"loops": a.loops, "split": a.split, "prompt_id": a.prompt, "prompt": PROMPTS[a.prompt],
        "subset": a.subset, "variant": a.variant, "attempts": a.attempts, "tasks": a.tasks,
        "max_tokens": a.max_tokens, "regenerations": a.regenerations, "shuffle": not a.no_shuffle,
        "start": a.start, "n": a.n, "run_tag": a.run_tag, "thinking": not a.no_thinking, "epochs": a.epochs,
        "model_revision": MODEL_REVISION, "server": manifest}
limit = (a.start, a.start + a.n) if a.n is not None else None
subset_dir = "" if a.subset == "all" else f"_{a.subset}"
# One sandbox per running sample, so sandboxes never limit how many requests run at once.
eval(task, model=model, limit=limit, epochs=a.epochs, metadata=info, log_model_api=True,
     max_samples=a.parallel, max_sandboxes=a.parallel,
     log_dir=f"{a.log_root}/{a.variant}/{a.prompt}/loops{a.loops}/{a.split}{subset_dir}{a.run_tag}",
     fail_on_error=False)
