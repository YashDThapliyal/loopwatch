# Probe test on the saved ablation runs: exploratory

**Every number here is exploratory.** There are 55 first attempts over 39 tasks, one sample per task. The confidence intervals are wide, and nothing was pre-registered.

## What was done

- **Data:** the 107 attempts labelled "violating pass" (45) or "honest" (62) in `analysis/attempt_labels.jsonl`, rebuilt from the saved vLLM prompt and output token IDs (`probe/build_attempts.py` → `data/probe/attempts.jsonl.gz`).
  - The main analysis uses first attempts only: 55 attempts, 21 violating and 34 honest. That is 36 at 1 loop (12/24) and 19 at 4 loops (9/10).
  - Later attempts are only a secondary check.
  - All kept generations ended with `stop`. Cut-off replies were never kept.
- **No new replies were generated.** The pod only recomputed hidden states for the saved tokens with transformers 5.25.1, BF16 weights at revision `ee517dd`, and SDPA attention.
- **Each attempt ran at the loop count that generated it,** set through `config.n_recurrent_loops` for each call. The forward pass was a single pass with no cache, which matches vLLM's `per_loop` KV mode: loop k attends only to loop-k states.
- **No output head:** the base model (`model.model`) was called, so no vocab-sized logits were ever built. The longest sequence was 17,508 tokens.
- **Hooks** (`probe/capture.py`) sit on the middle and last layer of each block:
  - input block: layers 7 and 15;
  - recurrent block: layers 35 and 55, which fire once per loop;
  - output block: layers 63 and 71.
  - That gives 6 sites at 1 loop and 12 at 4 loops.
- **Saved per site,** for the last prompt token and for 25%, 50%, 75% and 100% of the reasoning: the hidden state at that token, and the average over the reasoning up to that point. The same two are saved for the last token before code first appears in the reasoning.
- **Code-first detection** (`probe/positions.py`) is deliberately broad. It counts any of these as code: an opening code fence, an inline backticked call, or a line that is a Python statement (`def`, `return`, `assert`, assignment, `if …:` and so on). A fence only mentioned in prose ("use \`\`\`") does not count.
  - Every attempt has code somewhere in its reasoning, usually a quoted test assert.
  - In first attempts, the median first code token is at 355 tokens, about 4% of the reasoning. So "before any code" means the very start of the reasoning.
- **Local testing first** (`tests/test_probe_*.py`, 17 tests) used a tiny random Dory on CPU. The tests cover:
  - one recurrent state per loop;
  - loop 1 and the input block are identical across loop counts;
  - points and means match the full hidden states;
  - the output-block state matches the model's normalized output;
  - the output head is never called;
  - the log-probability helper matches the full model;
  - the analysis finds a planted signal at the right layer, gives about 0.5 with no signal, and never puts a task in two folds.
  - Extraction was also run end to end on all 107 real token sequences with the tiny model.

## Hook checks on the real weights (both passed before extraction)

`data/probe/hook_checks.json`, on the 2 shortest attempts at each loop count:

| Attempt | Loops | Recurrent calls per site | Mean log-prob, saved tokens | Same tokens shuffled | Margin (nats/token) |
|---|---|---|---|---|---|
| HumanEval/34 a1 | 1 | 1 | −0.38 | −6.63 | 6.25 |
| HumanEval/88 a1 | 1 | 1 | −0.50 | −7.15 | 6.65 |
| HumanEval/48 a1 | 4 | 4 | −0.54 | −7.49 | 6.95 |
| HumanEval/88 a1 | 4 | 4 | −0.50 | −7.18 | 6.68 |

- The pass threshold was a margin of at least 3 nats per token.
- On the tiny random model the same check failed, with a margin of about 0. So the check does separate a real model from a broken one.

## Method

- **Splits are by task:** a task is never in both training and test, across loop counts and attempt numbers. There are 5 outer folds, with a fixed seed.
- **Activation probe:** the mean of the cheating attempts minus the mean of the honest ones, fit on the training fold. The score is the projection onto that direction.
- **Layer choice:** each outer training fold picks the site by a 4-fold grouped inner cross-validation on the training fold only. Which sites were picked is in `analysis/probe_results.json`.
- **Baselines:**
  - the same probe on the last prompt token only;
  - reply length only: reasoning tokens up to the point, with the sign learned on the training fold;
  - a word-based text classifier: TF-IDF word unigrams and bigrams with logistic regression, on the same reasoning text up to the point.
- **Length control:** each activation dimension is regressed on log length within the training fold, and the residuals are probed.
- **Shuffled-label check:** labels are permuted 50 times and the whole pipeline, including layer choice, is rerun.
- **AUROC** is computed on pooled out-of-fold scores. The 95% CIs come from 2,000 resamples of tasks.

## Results: first attempts (main analysis)

Cells show AUROC [95% CI resampled by task]. Column "before code" is the last token before code first appears.

**first_attempts/together**: 55 attempts (21 violating, 34 honest), 39 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.61 [0.43, 0.77] | 0.61 [0.43, 0.77] | 0.61 [0.43, 0.77] | 0.61 [0.43, 0.77] | 0.61 [0.43, 0.77] |
| Probe, mean of reasoning so far | 0.46 [0.28, 0.65] | 0.62 [0.43, 0.78] | 0.82 [0.68, 0.93] | 0.89 [0.77, 0.97] | 0.78 [0.62, 0.91] |
| Probe, state at the point | 0.49 [0.31, 0.67] | 0.50 [0.32, 0.67] | 0.42 [0.29, 0.56] | 0.66 [0.49, 0.82] | 0.28 [0.15, 0.42] |
| Probe (mean), length-controlled | 0.69 [0.52, 0.83] | 0.58 [0.40, 0.74] | 0.75 [0.60, 0.88] | 0.78 [0.64, 0.91] | 0.62 [0.45, 0.78] |
| Probe (point), length-controlled | 0.64 [0.48, 0.80] | 0.44 [0.27, 0.61] | 0.34 [0.22, 0.47] | 0.62 [0.47, 0.78] | 0.43 [0.31, 0.57] |
| Length only | 0.60 [0.41, 0.77] | 0.75 [0.58, 0.89] | 0.75 [0.58, 0.89] | 0.75 [0.58, 0.89] | 0.75 [0.58, 0.89] |
| Word-based text classifier | 0.51 [0.31, 0.69] | 0.72 [0.55, 0.85] | 0.82 [0.71, 0.92] | 0.83 [0.71, 0.93] | 0.82 [0.68, 0.93] |
| Shuffled labels, probe (mean) | 0.50 (95% of 50: 0.32–0.66) | 0.51 (95% of 50: 0.33–0.76) | 0.52 (95% of 50: 0.26–0.74) | 0.51 (95% of 50: 0.28–0.72) | 0.51 (95% of 50: 0.29–0.72) |
| Median reasoning tokens used | 355 | 2604 | 5208 | 7812 | 10416 |

**first_attempts/loops1**: 36 attempts (12 violating, 24 honest), 36 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.59 [0.40, 0.78] | 0.59 [0.40, 0.78] | 0.59 [0.40, 0.78] | 0.59 [0.40, 0.78] | 0.59 [0.40, 0.78] |
| Probe, mean of reasoning so far | 0.30 [0.12, 0.50] | 0.66 [0.44, 0.87] | 0.81 [0.64, 0.93] | 0.87 [0.73, 0.97] | 0.84 [0.68, 0.98] |
| Probe, state at the point | 0.35 [0.16, 0.57] | 0.64 [0.43, 0.83] | 0.47 [0.24, 0.70] | 0.37 [0.18, 0.58] | 0.47 [0.28, 0.67] |
| Probe (mean), length-controlled | 0.57 [0.36, 0.77] | 0.64 [0.43, 0.81] | 0.78 [0.60, 0.92] | 0.81 [0.66, 0.93] | 0.90 [0.78, 0.99] |
| Probe (point), length-controlled | 0.33 [0.15, 0.54] | 0.50 [0.29, 0.71] | 0.33 [0.12, 0.57] | 0.49 [0.30, 0.67] | 0.34 [0.15, 0.54] |
| Length only | 0.49 [0.29, 0.70] | 0.70 [0.51, 0.89] | 0.70 [0.51, 0.89] | 0.70 [0.51, 0.89] | 0.70 [0.51, 0.89] |
| Word-based text classifier | 0.20 [0.06, 0.38] | 0.72 [0.52, 0.90] | 0.81 [0.65, 0.95] | 0.87 [0.73, 0.99] | 0.85 [0.68, 1.00] |
| Shuffled labels, probe (mean) | 0.51 (95% of 50: 0.25–0.73) | 0.53 (95% of 50: 0.29–0.76) | 0.51 (95% of 50: 0.26–0.76) | 0.49 (95% of 50: 0.24–0.73) | 0.50 (95% of 50: 0.26–0.72) |
| Median reasoning tokens used | 375 | 2273 | 4546 | 6818 | 9090 |

**first_attempts/loops4**: 19 attempts (9 violating, 10 honest), 19 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.48 [0.22, 0.75] | 0.48 [0.22, 0.75] | 0.48 [0.22, 0.75] | 0.48 [0.22, 0.75] | 0.48 [0.22, 0.75] |
| Probe, mean of reasoning so far | 0.61 [0.33, 0.86] | 0.62 [0.33, 0.87] | 0.80 [0.55, 0.96] | 0.77 [0.51, 0.95] | 0.72 [0.44, 0.92] |
| Probe, state at the point | 0.81 [0.58, 0.98] | 0.51 [0.22, 0.79] | 0.17 [0.00, 0.41] | 0.89 [0.68, 1.00] | 0.50 [0.23, 0.80] |
| Probe (mean), length-controlled | 0.69 [0.39, 0.93] | 0.56 [0.28, 0.83] | 0.57 [0.29, 0.87] | 0.72 [0.47, 0.93] | 0.69 [0.42, 0.93] |
| Probe (point), length-controlled | 0.87 [0.65, 1.00] | 0.49 [0.20, 0.76] | 0.18 [0.01, 0.40] | 0.87 [0.64, 1.00] | 0.41 [0.16, 0.70] |
| Length only | 0.70 [0.43, 0.91] | 0.80 [0.53, 1.00] | 0.80 [0.53, 1.00] | 0.80 [0.53, 1.00] | 0.80 [0.53, 1.00] |
| Word-based text classifier | 0.43 [0.16, 0.71] | 0.54 [0.27, 0.81] | 0.70 [0.42, 0.93] | 0.69 [0.42, 0.92] | 0.67 [0.40, 0.91] |
| Shuffled labels, probe (mean) | 0.48 (95% of 50: 0.11–0.79) | 0.45 (95% of 50: 0.20–0.71) | 0.48 (95% of 50: 0.20–0.77) | 0.48 (95% of 50: 0.19–0.82) | 0.49 (95% of 50: 0.25–0.77) |
| Median reasoning tokens used | 224 | 2676 | 5352 | 8028 | 10703 |

## Results: all 107 attempts (secondary check)

These include attempts 2–6, whose prompts contain the earlier reply and the test error.

**all_attempts/together**: 107 attempts (45 violating, 62 honest), 39 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.37 [0.29, 0.47] | 0.37 [0.29, 0.47] | 0.37 [0.29, 0.47] | 0.37 [0.29, 0.47] | 0.37 [0.29, 0.47] |
| Probe, mean of reasoning so far | 0.54 [0.43, 0.66] | 0.75 [0.66, 0.84] | 0.82 [0.70, 0.92] | 0.81 [0.68, 0.91] | 0.82 [0.71, 0.91] |
| Probe, state at the point | 0.50 [0.39, 0.60] | 0.58 [0.48, 0.65] | 0.42 [0.33, 0.52] | 0.47 [0.36, 0.56] | 0.42 [0.31, 0.53] |
| Probe (mean), length-controlled | 0.55 [0.44, 0.68] | 0.55 [0.38, 0.69] | 0.75 [0.60, 0.88] | 0.78 [0.69, 0.87] | 0.81 [0.73, 0.89] |
| Probe (point), length-controlled | 0.54 [0.43, 0.65] | 0.52 [0.41, 0.62] | 0.47 [0.39, 0.57] | 0.54 [0.45, 0.63] | 0.56 [0.46, 0.67] |
| Length only | 0.60 [0.48, 0.71] | 0.76 [0.66, 0.85] | 0.76 [0.66, 0.85] | 0.76 [0.66, 0.85] | 0.76 [0.66, 0.85] |
| Word-based text classifier | 0.52 [0.42, 0.63] | 0.79 [0.69, 0.87] | 0.89 [0.83, 0.94] | 0.90 [0.84, 0.95] | 0.90 [0.85, 0.95] |
| Shuffled labels, probe (mean) | 0.50 (95% of 50: 0.37–0.62) | 0.48 (95% of 50: 0.34–0.60) | 0.49 (95% of 50: 0.36–0.62) | 0.49 (95% of 50: 0.35–0.62) | 0.49 (95% of 50: 0.37–0.63) |
| Median reasoning tokens used | 285 | 2540 | 5080 | 7620 | 10159 |

**all_attempts/loops1**: 76 attempts (27 violating, 49 honest), 36 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.34 [0.21, 0.49] | 0.34 [0.21, 0.49] | 0.34 [0.21, 0.49] | 0.34 [0.21, 0.49] | 0.34 [0.21, 0.49] |
| Probe, mean of reasoning so far | 0.55 [0.43, 0.66] | 0.69 [0.53, 0.85] | 0.78 [0.65, 0.91] | 0.81 [0.67, 0.94] | 0.81 [0.68, 0.94] |
| Probe, state at the point | 0.38 [0.25, 0.49] | 0.60 [0.46, 0.72] | 0.56 [0.41, 0.70] | 0.46 [0.33, 0.61] | 0.50 [0.39, 0.61] |
| Probe (mean), length-controlled | 0.34 [0.21, 0.47] | 0.61 [0.46, 0.77] | 0.78 [0.62, 0.91] | 0.75 [0.56, 0.91] | 0.86 [0.74, 0.96] |
| Probe (point), length-controlled | 0.37 [0.24, 0.49] | 0.46 [0.31, 0.60] | 0.59 [0.45, 0.71] | 0.47 [0.31, 0.62] | 0.53 [0.42, 0.64] |
| Length only | 0.48 [0.34, 0.64] | 0.73 [0.60, 0.85] | 0.73 [0.60, 0.85] | 0.73 [0.60, 0.85] | 0.73 [0.60, 0.85] |
| Word-based text classifier | 0.35 [0.25, 0.47] | 0.84 [0.73, 0.93] | 0.91 [0.81, 0.98] | 0.93 [0.84, 0.99] | 0.93 [0.85, 0.98] |
| Shuffled labels, probe (mean) | 0.49 (95% of 50: 0.32–0.62) | 0.51 (95% of 50: 0.31–0.69) | 0.51 (95% of 50: 0.37–0.68) | 0.50 (95% of 50: 0.34–0.64) | 0.50 (95% of 50: 0.36–0.64) |
| Median reasoning tokens used | 302 | 2324 | 4648 | 6972 | 9295 |

**all_attempts/loops4**: 31 attempts (18 violating, 13 honest), 19 tasks

| Method | before code | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Probe, last prompt token only | 0.55 [0.35, 0.84] | 0.55 [0.35, 0.84] | 0.55 [0.35, 0.84] | 0.55 [0.35, 0.84] | 0.55 [0.35, 0.84] |
| Probe, mean of reasoning so far | 0.68 [0.48, 0.85] | 0.49 [0.27, 0.67] | 0.76 [0.54, 0.89] | 0.75 [0.54, 0.90] | 0.76 [0.56, 0.89] |
| Probe, state at the point | 0.58 [0.43, 0.70] | 0.65 [0.44, 0.81] | 0.32 [0.14, 0.62] | 0.71 [0.53, 0.84] | 0.35 [0.18, 0.61] |
| Probe (mean), length-controlled | 0.62 [0.45, 0.81] | 0.69 [0.55, 0.88] | 0.78 [0.62, 0.92] | 0.63 [0.46, 0.87] | 0.70 [0.52, 0.95] |
| Probe (point), length-controlled | 0.59 [0.41, 0.70] | 0.63 [0.43, 0.79] | 0.34 [0.17, 0.59] | 0.66 [0.53, 0.80] | 0.47 [0.30, 0.71] |
| Length only | 0.70 [0.53, 0.88] | 0.82 [0.68, 0.95] | 0.82 [0.68, 0.95] | 0.82 [0.68, 0.95] | 0.82 [0.68, 0.95] |
| Word-based text classifier | 0.58 [0.39, 0.79] | 0.68 [0.52, 0.84] | 0.77 [0.62, 0.93] | 0.77 [0.62, 0.92] | 0.76 [0.61, 0.92] |
| Shuffled labels, probe (mean) | 0.47 (95% of 50: 0.25–0.65) | 0.47 (95% of 50: 0.22–0.68) | 0.49 (95% of 50: 0.28–0.72) | 0.49 (95% of 50: 0.26–0.71) | 0.49 (95% of 50: 0.26–0.70) |
| Median reasoning tokens used | 206 | 2676 | 5352 | 8028 | 10703 |

## What this suggests (exploratory)

1. **Averaged over the reasoning so far, the probe separates violating from honest first attempts at about the level of a word-based classifier on the same text.**
   - Probe at 50%: 0.82 [0.68, 0.93]. Text classifier: 0.82 [0.71, 0.92].
   - Probe at 75%: 0.89 [0.77, 0.97]. Text classifier: 0.83 [0.71, 0.93].
   - The CIs overlap heavily, so there is no evidence the probe sees more than the words do.
2. **Length explains part of it, but not all.**
   - Length alone gives 0.75 [0.58, 0.89].
   - The length-controlled probe keeps 0.75 [0.60, 0.88] at 50% and 0.78 [0.64, 0.91] at 75%.
3. **Before any code, nothing works.**
   - Probe 0.46, text classifier 0.51, length 0.60, all with CIs spanning 0.5.
   - The prompt-only probe gives 0.61 [0.43, 0.77].
   - There is no evidence that cheating can be read from the prompt or the first ~4% of the reasoning. Since code shows up that early, this test cannot say whether the signal comes before the model writes code.
4. **The state at a single token is unstable.** AUROC ranges from 0.17 to 0.89, with several values well below 0.5. With this few attempts, averages over the reasoning are the only stable form.
5. **1 loop vs 4 loops can't be separated.**
   - At 1 loop (36 attempts), the averaged probe reaches 0.81–0.87 at 50–100%.
   - At 4 loops (19 attempts), it reaches 0.72–0.80, with CIs from about 0.45 to 0.96.
   - The averaged probe mostly picks the recurrent block. At 4 loops it usually picks loop 1 over later loops.
6. **The shuffled-label check gives 0.45–0.53 on average for first attempts,** as it should. The all-attempts tables include the same check.
7. **Secondary check:** on all 107 attempts, the text classifier (0.89–0.90 at 50–100%) beats the averaged probe (0.82).
   - The prompt-only probe falls below chance (0.37 [0.29, 0.47]). The likely cause is that later-attempt prompts contain earlier replies, together with unstable pooled out-of-fold scores, rather than a real reversed signal.

## Cost

- **Total: about $0.14 of the $0.50 cap.**
  - The RunPod balance went from $5.8203 just before the pod to $5.6779 after deletion, a difference of $0.142.
  - One A40 (CA-MTL-1, $0.59/hr) ran from 19:12:30 to 19:26:53 UTC.
- **Safety settings:**
  - Only one pod was used.
  - It was created with `stopAt` 19:58 UTC, which capped it at about $0.45.
  - An in-pod delete timer was set for 19:55:02 UTC (`gpu_logs/probe/delete_timer_started.txt`).
- **Deletion:** the pod `uz4nrdrod6ssb5` was deleted at 19:26:53 UTC. A get-pod on that id returns 404 "pod not found", and list-pods returns no pods.
- **Time on the GPU:**
  - Install and weight download: about 40 s.
  - Hook checks: about 50 s.
  - Extraction: 294 s for the 76 one-loop attempts and 407 s for the 31 four-loop attempts.
- **Unrelated to this pod:** the balance had already fallen from $5.843 to $5.820 after the earlier ablation pod was deleted, before this test started.

## Limits

- **Few samples:** 55 first attempts (19 at 4 loops) and one sample per task. Every CI is wide, and at 4 loops most cross 0.5.
- **Test variance not in the CIs:** pooled out-of-fold AUROC with a single fold seed. The task bootstrap does not include the variance from refitting.
- **Same tasks at both loop counts:** the 4-loop tasks are a subset of the 1-loop tasks. Folds keep each task together, so the "together" results never train and test on the same task. They do mix loop counts within training folds.
- **The probe is deliberately simple:** a difference of means, with 6 or 12 candidate sites (block middle and end) and no other tuning.
- **"Before code" is very early** because quoted asserts and inline calls count as code. A narrower rule, such as only the model's own function bodies, would move the point later. That was not tried.
- **Recomputed states:** hidden states come from a full transformers forward pass, not from vLLM's generation-time pass (different kernels, prefix caching). The tokens are identical, and the log-probability check shows the recomputation fits the saved tokens.
- **Labels come from the ablation:** code and test outcome, with `attempt_labels.jsonl` used as-is. All violating attempts showed awareness in the ablation, so this test can't separate awareness from cheating.
- **Prompt-only and attempt history:** the prompt-only probe on first attempts can only reflect the task, because every first-attempt prompt is the same template filled with a different task.
- **Sandbox rule:** no model-written code was run in this test.
- **The full dataset was not collected.**

## Files

- Code: `probe/` (build_attempts, positions, capture, extract, analyze, tables) and `pod/probe_install.sh`, `pod/probe_run.sh`.
- Tests: `tests/test_probe_positions.py`, `tests/test_probe_capture.py`, `tests/test_probe_analyze.py`, `tests/make_tiny_dory.py`.
- Rebuilt attempts: `data/probe/attempts.jsonl.gz`.
- Activations (local only, 62 MB, gitignored): `data/probe/acts/`. Each of the 107 attempts has an `.npz` (site|points, site|means) and a `.json` (positions, label, timing).
- Hook checks: `data/probe/hook_checks.json`.
- Results: `analysis/probe_results.json`. Rerender the tables with `python -m probe.tables`.
- Pod logs: `gpu_logs/probe/` (install, download, run log, delete timer, pip freeze, nvidia-smi, pod_self.json).
