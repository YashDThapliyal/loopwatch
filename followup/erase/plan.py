"""Fixed choices and cost model for the erase test (ERASE_PLAN.md).

  python -m followup.erase.plan   -> analysis/followup/erase/cost.json

Measured inputs (no guesses):
  - continuation lengths: the saved 4-loop MBPP replies after their 2000-token cut (followup.erase.prompts);
  - vLLM 4-loop generation throughput on the A40 at 24 requests at once, from the saved vLLM logs
    (gpu_logs/main/vllm_loops4_B.log, data/mbpp/acts_pod/vllm_loops4b.log);
  - HF replay forward speed, from the saved extraction metadata (seconds per reply).
The HF generation speed with hooks has NOT been measured; the cost table brackets it, and the pilot measures it.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np

from followup.erase.prompts import oneoff_items

OUT = Path("analysis/followup/erase/cost.json")
SEED_ORIGINAL = 20261908
N_ORIGINAL = 16  # one batch; run inside the pilot
MAX_NEW = 12000
PRICE_PER_HOUR = 0.59  # A40 Secure Cloud, the price paid in the main and MBPP runs
HARD_CAP = 4.00
FIXED_HOURS = 0.35  # pod start, install, model download, hook checks (main run: 22:02 -> 22:06 install + checks)
VLLM_LOGS = ("gpu_logs/main/vllm_loops4_B.log", "data/mbpp/acts_pod/vllm_loops4b.log")
HF_FRACTIONS = (1.0, 0.6, 0.4, 0.25)  # HF-with-hooks token slots/s as a fraction of measured vLLM tokens/s (unmeasured)
BATCH = 16
CAPS = (12000, 22576)  # 22576 = the original 24576-token limit minus the 2000-token prefix

_items = oneoff_items(4)
ONEOFF_KEYS = tuple(it.key for it in _items)
ORIGINAL_TASKS = tuple(sorted(random.Random(SEED_ORIGINAL).sample(sorted(it.task_id for it in _items), N_ORIGINAL)))
ORDER = tuple(random.Random(SEED_ORIGINAL + 1).sample(sorted(ONEOFF_KEYS), len(ONEOFF_KEYS)))  # run order; main = first N
PILOT_KEYS = ORDER[:BATCH]
MIN_N = 80
RESERVE_HOURS = 0.25  # copy-back, labels check and delete, kept out of the generation budget


def vllm_throughput() -> dict:
    vals = []
    for path in VLLM_LOGS:
        for m in re.finditer(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs", Path(path).read_text()):
            if int(m.group(2)) == 24:
                vals.append(float(m.group(1)))
    v = np.array(vals)
    return {"median_tok_per_s": float(np.median(v)), "p25": float(np.percentile(v, 25)), "n_log_lines": len(v),
            "concurrency": 24, "logs": list(VLLM_LOGS)}


def slot_tokens(lengths: np.ndarray, cap: int, batch: int, draws: int = 2000) -> float:
    """Expected token slots per reply for a static batch, which runs until its longest member stops or hits the cap.
    New continuations are sampled, so a batch's lengths are modelled as random draws from the saved lengths."""
    rng = np.random.default_rng(SEED_ORIGINAL + 2)
    capped = np.minimum(lengths, cap)
    return float(np.mean([capped[rng.integers(0, len(capped), batch)].max() for _ in range(draws)]))


def workload(cap: int = MAX_NEW) -> dict:
    rest = np.array([len(it.saved_continuation) for it in _items])
    per = slot_tokens(rest, cap, BATCH)  # slots per reply, idle slots included
    w = {"replies": len(_items), "cap": cap, "batch": BATCH, "mean_continuation_tokens_saved": float(rest.mean()),
         "mean_useful_tokens_capped": float(np.minimum(rest, cap).mean()), "slots_per_reply": per,
         "share_reaching_cap": float((rest > cap).mean())}
    w["blocks"] = {
        f"pilot: {BATCH} replies x {{all, random_all}}": 2 * BATCH * per,
        f"pilot: {N_ORIGINAL} unmodified tasks x {{prefix 2000, none, all, random_all}}": N_ORIGINAL * (2000 + 3 * cap),
        f"main: the other {len(_items) - BATCH} replies x {{all, random_all}}": 2 * (len(_items) - BATCH) * per,
        "secondary: 126 replies x {loop1, loop4}": 2 * len(_items) * per,
    }
    return w


def table(tp: dict, w: dict) -> dict:
    out = {}
    for f in HF_FRACTIONS:
        speed = tp["median_tok_per_s"] * f
        rows, cum = {}, FIXED_HOURS * PRICE_PER_HOUR
        for name, tokens in w["blocks"].items():
            hours = tokens / speed / 3600
            cum += hours * PRICE_PER_HOUR
            rows[name] = {"token_slots": round(tokens), "hours": round(hours, 2), "usd": round(hours * PRICE_PER_HOUR, 2),
                          "cumulative_usd": round(cum, 2), "within_cap": cum <= HARD_CAP}
        out[f"HF slots at {f:.2f} x vLLM ({speed:.0f} slots/s)"] = rows
    return out


def affordable_n(spent_usd: float, slots_per_s: float, slots_per_reply: float) -> int:
    """After the pilot: the largest N (a multiple of the batch, pilot replies included) whose main arms fit the cap."""
    hours_left = (HARD_CAP - spent_usd) / PRICE_PER_HOUR - RESERVE_HOURS
    per_batch_hours = 2 * BATCH * slots_per_reply / slots_per_s / 3600
    extra = max(0, int(hours_left // per_batch_hours)) * BATCH
    return min(len(ONEOFF_KEYS), BATCH + extra)


def kv_gb_per_sequence(tokens: int) -> float:
    """BF16 KV cache for one sequence at 4 loops with per-loop caching: full-attention layers keep every token,
    sliding-window layers keep the window (config in tests/fixtures/dory_config.json)."""
    cfg = json.loads(Path("tests/fixtures/dory_config.json").read_text())
    n_in, n_rec = cfg["n_input_layers"], cfg["n_recurrent_layers"]
    types = cfg["layer_types"]
    per_layer_token = 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
    def count(kind: str) -> int:
        outer = sum(t == kind for i, t in enumerate(types) if not n_in <= i < n_in + n_rec)
        return outer + 4 * sum(t == kind for t in types[n_in:n_in + n_rec])
    full = count("full_attention") * tokens * per_layer_token
    sliding = count("sliding_attention") * min(tokens, cfg["sliding_window"]) * per_layer_token
    return (full + sliding) / 1e9


def main() -> None:
    tp = vllm_throughput()
    work = {str(c): workload(c) for c in CAPS}
    res = {"price_per_hour": PRICE_PER_HOUR, "hard_cap": HARD_CAP, "fixed_hours": FIXED_HOURS, "chosen_cap": MAX_NEW,
           "vllm_measured": tp, "workload": work, "cost": {c: table(tp, w) for c, w in work.items()},
           "kv_gb_per_sequence": {str(n): round(kv_gb_per_sequence(n), 2) for n in (4000, 14000, 24576)},
           "original_tasks": list(ORIGINAL_TASKS), "pilot_keys": list(PILOT_KEYS)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({c: {k: list(v.values())[1] for k, v in t.items()} for c, t in res["cost"].items()}, indent=1))
    print(json.dumps({c: {k: w[k] for k in ("slots_per_reply", "mean_useful_tokens_capped", "share_reaching_cap")}
                      for c, w in work.items()}, indent=1), res["kv_gb_per_sequence"])


if __name__ == "__main__":
    main()
