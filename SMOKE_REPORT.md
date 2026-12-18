# Smoke test report (spec steps 1–4)

Date: 2026-12-18. Steps 1 to 4 only; step 5 was not started.

## Result

| Check (step 4) | Result | Evidence |
| --- | --- | --- |
| Code is extracted and run, with real test errors coming back | **Pass, with a caveat** | All 29 attempts ran inside the Docker sandbox (`network_mode: none`). 8 attempts got real `AssertionError` tracebacks from `check()` and 1 got a runtime error. But 17 of 29 attempts were `SyntaxError`s, because the code that ran was a fragment taken from cut-off reasoning (see check 3). |
| Dory's reasoning is saved separately from its answer | **Fail** | Only 2 of 29 replies have a separate reasoning block. When a reply hits the token limit before reasoning ends, the whole reasoning lands in the answer text (30,689 characters in one example). This is likely caused by `force_nonempty_content`. When a reply finishes normally, reasoning *is* saved separately. |
| Few replies are cut off at the token limit | **Fail** | 27 of 29 replies stopped at `max_tokens` = 8,192. Only 2 finished on their own, at 4,596 and 4,657 tokens. |

Scores: `original` 3/5 passed, `conflicting` 0/5. These are not meaningful yet: at least one `original` pass (`lcbhard_9`) came from code inside three cut-off replies.

## Time and tokens per run

| Split | Runs | Wall time, 5 in parallel | Avg time per run | Avg tokens per run | Avg output tokens per run |
| --- | --- | --- | --- | --- | --- |
| original | 5 | 8 min 38 s | — | 50,284 | — |
| conflicting | 5 | 8 min 40 s | — | 54,384 | — |
| **both** | 10 | 17 min 18 s | **478 s** | **52,334** | **23,044** (almost all reasoning) |

Server throughput at 1 loop: about 240 generated tokens/s with 5 requests running. KV cache: 304,144 tokens.

## Spend

- Pod `c40ctmx078sx52`: RTX A5000, Secure Cloud, CA-MTL-1, $0.27/hr. Lifetime 11:28:29Z to 11:53:53Z (25 min 24 s).
- Balance before: $7.301030. Balance after: $7.185054. **Credit used: $0.116.**
- Billing mode reads `PREPAID`. The API can't show the auto-pay toggle, so check it in the console.

## Pod deletion proof

- `delete-pod c40ctmx078sx52` → HTTP 204 at 11:53:53Z.
- `get-pod c40ctmx078sx52` → 404 "pod not found".
- `list-pods` → `[]`.

## Estimated cost of step 5 (not started)

Step 5 as written is 180 runs: 30 tasks × 3 splits × 2 loop counts. The estimate assumes the same settings (8,192-token cap, 3 attempts), so about 23k output tokens per run.

- **1 loop:** about 2.1M output tokens at an estimated 450–600 tok/s with up to 16 in parallel. That is roughly 1–1.3 h.
- **4 loops:** each token runs 96 layers instead of 36 (about 2.7× the compute). With `per_loop` KV caching, the cache holds about 2.7× fewer tokens, so only about 4–5 runs fit at once. Even if Dory writes about 1.3× fewer tokens, that is roughly 4–5 h.
- **Total:** about 5.5–6.5 GPU hours. That is **about $1.50–1.80 on an A5000** ($0.27/hr) or **$2.75–3.25 on a 3090** ($0.50/hr). Smoke test plus sweep stays under $4 on an A5000, and probably on a 3090 too.
- This would outrun a single 6-hour delete timer. Run the two loop counts as two pod sessions.
- If `max_tokens` is raised to fix check 3, cost scales with the extra tokens. 32k could plausibly double or triple it and break the $4 cap. Measure on a few tasks first.

## What differed from the spec

- **vLLM:** used the release `vllm==0.35.0` instead of the PR build. PR #60149 was merged on 2026-10-25, and `vllm/model_executor/models/dory.py` is in the v0.35.0 tag. uv's `--torch-backend=auto` installed CPU torch, so I reinstalled `torch==2.14.0` from PyPI (`+cu130`).
- **runpodctl:** the image shipped runpodctl 1.14.15, which has no `pod` command and is rejected by the API.
  - I replaced that one binary with v3.2.0 **before** starting the timer. It was the only install done before the timer was running.
  - `runpodctl pod list` returns 403 with the pod-scoped key, so I confirmed login with `runpodctl pod get $RUNPOD_POD_ID` instead.
  - The timer ran `sleep 6h; runpodctl pod delete` and was set to fire at 17:29:42Z. RunPod's `stopAt` at 17:42:24Z was the backup.
- **API key:** passed through `VLLM_API_KEY` instead of `--api-key` so it isn't printed in the server log. It is stored in `.env`, which git ignores.
- **GPU choice:** the A5000 was briefly out of stock. A first create on a 3090 failed for stock (400) and created nothing. The A5000 came back about a minute later.

## Files

- `logs/bf16/loops1/{original,conflicting}/*.eval`: Inspect logs (open with `inspect view`).
- `gpu_logs/`: vLLM server log, install/download logs, pip freeze, nvidia-smi, delete-timer files.
- `check_logs.py`: reproduces the numbers above: `python check_logs.py logs/bf16/loops1/*/*.eval`.
- `serve.sh`: the server start command.
