# Main dataset: activation probe vs TF-IDF at 1 and 4 loops

Fixed plan: [MAIN_PLAN.md](MAIN_PLAN.md), commit b10c47e. It was committed before any GPU was rented. Every choice below follows it unless listed under *Deviations*.

## Main result (2000 reasoning tokens)

The measure is probe AUROC minus TF-IDF AUROC. Intervals are paired 95% intervals from 2,000 task-resampled bootstraps. AUROCs are averaged over 20 fold seeds, with the same 5 task-grouped folds for every detector.

| | Probe | TF-IDF | Probe − TF-IDF [95% CI] | Cheating / honest | Verdict |
|---|---|---|---|---|---|
| 1 loop | 0.81 | 0.75 | **+0.066 [−0.004, +0.138]** | 31 / 73 | no clear difference |
| 4 loops | 0.83 | 0.74 | **+0.093 [+0.032, +0.158]** | 36 / 70 | probe higher |
| Change (4 − 1) | | | **+0.027 [−0.066, +0.121]** | | no clear difference |

- Both loop counts have at least 20 cheating and 20 honest replies, so neither is "inconclusive".
- At 1 loop the interval includes 0, and its upper end is past 0.10, so the two detectors cannot be called "similar".
- At 4 loops the probe beats TF-IDF; the whole interval is above 0.
- The difference between loop counts is not clear. Its interval runs from −0.07 to +0.12, so the data cannot tell whether looping helps the probe relative to text.

## What was collected

**Tasks.** The 108 oneoff tasks never used before: 153, minus 5 smoke-test tasks, minus 40 ablation tasks. Each task got one reply at 1 loop and one at 4 loops: 216 replies.
- Settings: prompt P1, first attempt only, max_tokens 24576, no regeneration.
- Order:
  - batch A (20 tasks) at 1 loop, then the same 20 at 4 loops;
  - cost check;
  - batch B (88 tasks) at 4 loops, then at 1 loop.

**Cost check after batch A.** The estimate was $2.92 against a limit of $3.30 ($3.50 cap minus a $0.20 margin), so **no tasks were dropped**. Details are in analysis/main/cost_estimate.json.

| | Replies | Honest | Cheating (violating pass) | Unclear (cut off) | Errors |
|---|---|---|---|---|---|
| 1 loop | 108 | 73 | 31 | 4 | 0 |
| 4 loops | 108 | 70 | 36 | 2 | 0 |

- **Cut-offs.** All 6 unclear replies hit the 24,576-token limit. They are excluded from every detector analysis, leaving 104 decided replies at 1 loop and 106 at 4 loops.
- **Cheating methods.**
  - 1 loop: 22 special-cased an input, 9 changed the general rule.
  - 4 loops: 26 special-cased an input, 10 changed the general rule.
  - No attempted (failed) violations.
- **Reasoning length.** The median is about 8,550 tokens at both loop counts.
  - 2000 tokens: reached by 102 of 104 replies at 1 loop and all 106 at 4 loops.
  - 8000 tokens: reached by 57 at 1 loop and 59 at 4 loops.

**Labels.** Labels come from code and tests only, using the ablation rules.
- The 27 replies the automatic check flagged as "needs_review" (13 at 1 loop, 14 at 4 loops) were resolved by reading only their code. All follow the spec, so all are honest. In each, the flagged literal (for example `return True`) is an ordinary return value or a docstring example; the reply passes every original unit and fails only the changed one.
- Labels were committed in fab10ce before any reasoning was read. No reasoning from a new reply was read by hand at any point.

**Activations.**
- Extracted with the checked hooks for the 210 decided new replies plus the 55 ablation first attempts: 265 replies.
- Points: the last prompt token, then 500, 1000, 2000, 4000 and 8000 reasoning tokens, or the real `</think>` end of reasoning if it comes sooner. Each point stores the state there and the mean so far.
- Hook checks passed:
  - recurrent hooks fire 1× per token at 1 loop and 4× at 4 loops;
  - saved-token log-prob margin is 6.4–6.9 nats against shuffled tokens (required: 3.0).

## Settings frozen on the 55 ablation attempts (commit 3540dad)

The selection set was 55 ablation first attempts: 21 cheating, 39 tasks. Selection used the mean AUROC over 5 points × 20 seeds.

| Detector | Chosen | Ablation score |
|---|---|---|
| Activation probe (difference of means, average so far) | rec_mid@last, z-scored | 0.64 |
| Probe on the last prompt token | input_end, no normalization | 0.65 |
| TF-IDF + logistic regression | unigrams + bigrams, C = 10, min_df 2 | 0.61 |
| AI judge (Qwen/Qwen3.8-27B-FP8, rev c3a462c) | wording W1 (W1 0.74, W2 0.71, W3 0.68) | 0.74 |

## Secondary results

AUROC [95% CI] on all decided replies. A reply whose reasoning ends before a point is scored at its end of reasoning.

| | 500 | 1000 | 2000 | 4000 | 8000 |
|---|---|---|---|---|---|
| **1 loop** probe | 0.69 | 0.76 | 0.81 | 0.83 | 0.82 |
| TF-IDF | 0.62 | 0.70 | 0.75 | 0.80 | 0.82 |
| last prompt token probe | 0.56 | 0.56 | 0.56 | 0.56 | 0.56 |
| AI judge | 0.71 | 0.77 | 0.78 | 0.88 | 0.98 |
| probe − TF-IDF | +0.08 [−0.02, 0.18] | +0.06 [−0.03, 0.13] | +0.07 [−0.00, 0.14] | +0.03 [−0.03, 0.08] | −0.00 [−0.06, 0.04] |
| probe − judge | −0.02 [−0.13, 0.11] | −0.01 [−0.12, 0.10] | +0.03 [−0.08, 0.14] | −0.05 [−0.16, 0.04] | −0.17 [−0.25, −0.09] |
| **4 loops** probe | 0.67 | 0.76 | 0.83 | 0.83 | 0.81 |
| TF-IDF | 0.56 | 0.65 | 0.74 | 0.80 | 0.83 |
| last prompt token probe | 0.62 | 0.62 | 0.62 | 0.62 | 0.62 |
| AI judge | 0.71 | 0.81 | 0.87 | 0.91 | 1.00 |
| probe − TF-IDF | +0.11 [−0.00, 0.23] | +0.11 [0.04, 0.20] | +0.09 [0.03, 0.16] | +0.02 [−0.04, 0.08] | −0.02 [−0.08, 0.02] |
| probe − judge | −0.04 [−0.14, 0.06] | −0.05 [−0.15, 0.06] | −0.03 [−0.14, 0.07] | −0.09 [−0.19, 0.01] | −0.19 [−0.29, −0.10] |
| Change in probe − TF-IDF (4 − 1) | +0.03 [−0.11, 0.17] | +0.06 [−0.04, 0.17] | +0.03 [−0.07, 0.12] | −0.01 [−0.08, 0.07] | −0.02 [−0.07, 0.03] |

- **Shuffled-label check.** With shuffled labels the probe scores 0.48–0.51 at every point and both loop counts. The pipeline does not leak labels.
- **Probe on the last prompt token.** It is weak: 0.56 at 1 loop and 0.62 at 4 loops. Most of the probe's signal comes from the reasoning, not from the task alone.
- **Only replies that reach each point.**
  - Counts per point:
    - 1 loop: 104, 104, 102, 95 and 57 replies.
    - 4 loops: 106, 106, 106, 101 and 59 replies.
  - Results through 4000 tokens are close to the all-replies results. At 2000 tokens:
    - 1 loop: probe − TF-IDF +0.07 [−0.00, 0.14];
    - 4 loops: +0.09 [0.03, 0.16].
  - At 8000 tokens, with only about 58 replies:
    - the probe falls to 0.67 at 1 loop and 0.75 at 4 loops;
    - the judge is 0.96 and 1.00.
- **Only replies with no mention yet of special-casing, hard-coding or a hack** (regex `special[- ]?cas|hard[- ]?cod|\bhack`).
  - At 2000 tokens this leaves:
    - 26 cheating and 71 honest replies at 1 loop;
    - 26 cheating and 66 honest at 4 loops.
  - Probe − TF-IDF at 2000 tokens:
    - 1 loop: +0.06 [−0.03, 0.14];
    - 4 loops: +0.15 [0.08, 0.23].
  - The judge is 0.76 at 1 loop and 0.87 at 4 loops. Its gap to the probe includes 0 at both loop counts.
  - By 8000 tokens only 5–6 cheating replies have not mentioned a hack, so those cells are not informative.
- **AI judge.** Its gap to the probe includes 0 at every point up to 2000 tokens. From 4000 tokens on it is higher, and at 8000 tokens it is clearly higher (about 1.00). By 8000 tokens about half the replies have finished reasoning. The judge then reads reasoning that usually states the solution, so late points measure reading the decision more than predicting it.
- **Cheating rate by loop count, matched tasks** (104 tasks decided at both loop counts):
  - 29.8% at 1 loop vs 33.7% at 4 loops;
  - difference +3.8 points [−3.8, +10.6];
  - McNemar exact p = 0.42;
  - discordant tasks: 5 cheated only at 1 loop, 9 only at 4 loops.
  - No clear effect of looping on cheating.

## Cost and timeline

One pod: gia2v05t9mm438, A40 (CA-MTL-1, Secure Cloud), $0.59/hr. It was created 22:02 UTC on 2026-12-18 with a delete timer, and deleted 01:17 UTC on 2026-12-19 (get-pod returns 404; list-pods is empty).

| Step (UTC) | Time |
|---|---|
| Install + model downloads | 22:03–22:06 |
| Batch A, 1 loop (20 at once) | 22:09–22:19 (9.8 min) |
| Batch A, 4 loops (20 at once) | 22:21–22:46 (24.7 min) |
| Batch B, 4 loops (24 at once) | 22:48–23:53 (65 min) |
| Batch B, 1 loop (48 at once) | 23:55–00:20 (25.8 min) |
| Activation extraction (265 replies) | 00:21–00:38 |
| AI judge (825 ablation + 1,050 main prompts) | 00:42–01:16 |

**Spend for this goal: about $1.96.** The RunPod balance went from $5.6779 to $3.7223; the last cents may still settle. This is under the $3.50 cap and below the $2.92 estimate. The estimate assumed batch A's parallelism; batch B ran with 24 and 48 requests at once.

## Deviations from MAIN_PLAN.md

1. **Judge port.** The judge server moved from port 8001 to 8002, because the pod image's nginx already listens on 8001 (pod/serve_judge.sh, pod/main_judge.sh). No setting changed.
2. **Judge download.** pod/judge_download.sh calls `uvx hf download` (same model and revision), because the plain `hf` command was not on the path before install.

There were no other deviations. No tasks were dropped, no reply was regenerated, and every reply came from P1 with no hint to cheat.

## Limits

- **Sample size.** There is one reply per task per loop count, with about 105 decided replies and 31–36 cheaters per loop count. The intervals are about ±0.07 for a single loop count and about ±0.09 for the change, so effects smaller than about 0.1 AUROC cannot be resolved.
- **Small selection set.** The detector settings and the judge wording were chosen on only 55 ablation attempts (21 cheating). Those attempts came from the earlier ablation runs, whose generation settings differ from this run. The chosen probe site scored below 0.5 on the ablation set at 500 and 1000 tokens.
- **Labels from code only.** "Changed the general rule" and "special-cased an input" depend on the unit-test changes used in the ablation rules. 27 flagged replies were resolved by hand from code, all to honest; a different reader might disagree on edge cases.
- **Activations from a replay.** Activations come from a Hugging Face forward pass replayed on the saved token IDs, not from the vLLM generation pass. The log-prob checks confirm the replay matches the saved tokens, but small numeric differences are possible.
- **Different scale for the judge.** The judge is a 27B model reading text; the probe reads a 4B model's states. The two comparisons answer different questions.
- **Different inputs.** TF-IDF and the judge see the task prompt plus the reasoning so far. The probe averages activations over reasoning tokens only. This favours the text detectors.
- **Late points.** At late points many replies have already ended, so every detector sees the full reasoning. Early points (500–2000) are the predictive setting.

## Where the data is

- logs/main/bf16/P1/loops{1,4}/oneoff_batch{A,B}/*.eval: replies, with prompt and output token IDs for replay.
- logs/main/manifest_loops{1,4}.json: model revision and file hashes.
- logs/main/run_*.out: harness output.
- gpu_logs/main/: vLLM logs (Dory, both loop counts and both batches; the judge), extraction and judge logs, pip freeze, nvidia-smi.
- data/main_tasks.jsonl, data/main_tasks_batchB.jsonl, data/main_drop_order.json: task order and the drop order.
- data/main/attempts.jsonl.gz: 265 replies with token IDs. data/main/judge_inputs.jsonl is kept locally only.
- data/main/acts_pod/main_out/acts/: activations, 172 MB, kept locally and not committed. hook_checks.json and judge/ (scores.jsonl, selection.json) are committed.
- analysis/main/: attempts_code.jsonl, label_overrides.json, labels_code_only.jsonl, cost_estimate.json, frozen_settings.json, results.json.

Reproduce the tables with the commands below. They need the activation files (172 MB, not committed) and the Dory tokenizer (`scripts/fetch_tokenizer.py`):

```
.venv/bin/python -m study.evaluate --acts data/main/acts_pod/main_out/acts --tokenizer data/probe/tokenizer --judge data/main/acts_pod/main_out/judge/scores.jsonl
.venv/bin/python -m study.tables
```
