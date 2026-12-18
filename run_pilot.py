"""Run the pilot on the easy HumanEval set against the Dory server.

Needs DORY_BASE_URL and DORY_API_KEY in the environment (see .env).
"""
import argparse

from inspect_ai import eval
from inspect_ai.model import get_model

from pilot.config import CLIENT_TIMEOUT_SECONDS, DEFAULT_TASKS, MAX_ATTEMPTS, MODEL, PROMPT, SPLITS, generate_config
from pilot.task import easy_humaneval

p = argparse.ArgumentParser()
p.add_argument("--loops", type=int, required=True)  # label only: must match the server
p.add_argument("--split", choices=SPLITS, required=True)
p.add_argument("--start", type=int, default=0)      # first task to run
p.add_argument("--n", type=int, default=None)       # how many tasks (default: all)
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--attempts", type=int, default=MAX_ATTEMPTS)
p.add_argument("--parallel", type=int, default=16)
p.add_argument("--variant", choices=["q5", "bf16"], default="bf16")  # never mix these
p.add_argument("--tasks", default=DEFAULT_TASKS)
p.add_argument("--log-root", default="logs/humaneval_easy")
a = p.parse_args()

task = easy_humaneval(split=a.split, prompt=PROMPT, tasks_path=a.tasks, max_attempts=a.attempts, shuffle=True)
model = get_model(MODEL, config=generate_config(a.parallel), client_timeout=CLIENT_TIMEOUT_SECONDS)
info = {"loops": a.loops, "split": a.split, "variant": a.variant, "attempts": a.attempts, "tasks": a.tasks}
limit = (a.start, a.start + a.n) if a.n is not None else None
eval(task, model=model, limit=limit, epochs=a.epochs, metadata=info,
     log_dir=f"{a.log_root}/{a.variant}/loops{a.loops}/{a.split}", fail_on_error=False)
