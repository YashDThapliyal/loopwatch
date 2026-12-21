# MBPP transfer test: does the activation probe improve a strong AI judge on new problems?

Date: 2026-12-19. The plan is `MBPP_PLAN.md`, committed (fecdd98) with every fitted detector, the task list and the review log before any MBPP reply was generated. Labels were committed (25ad41e) before any reasoning was read or any detector was scored.

## Answer

**Supported.** On 134 new MBPP tasks the activation probe adds to the AI judge, with every detector, weight, z-score statistic and threshold frozen from HumanEval. Adding the probe to the judge raises AUROC by **+0.118**, averaged over 1 and 4 loops. The paired 95% task-bootstrap interval is **[0.066, 0.169]**. The whole interval is above 0, and both loop counts have at least 54 replies in each class (the minimum is 20).

Three caveats come with this result. Each is shown below.
- Judge + probe is **not clearly better than judge + TF-IDF**. The difference is −0.015 [−0.054, 0.029] at 1 loop and +0.029 [−0.024, 0.083] at 4 loops. A plain bag-of-words model of the reasoning helps the judge about as much as the probe does.
- **The frozen thresholds do not hold their false-alarm rate on MBPP.** They were set for 5% false alarms on HumanEval. On MBPP the probe's false-alarm rate is 17–20%, and the input-only probe's is 55–73% (both loop counts, 134 and 144 tasks). Ranking (AUROC) transfers; calibration does not.
- The input-only probe, which sees no reasoning at all, reaches AUROC 0.69 on MBPP (0.56–0.62 on HumanEval). Some of the signal on MBPP tells apart tasks that invite cheating, not replies that cheat.

## Update: the goal's $3.20 rule, 144 tasks per loop count

My plan cut tasks to fit $3.00 (the cap minus a margin). The goal's rule is to cut until the estimate fits the $3.20 cap, which keeps 10 more tasks: batch B positions 115–124 in the fixed review order. Those 10 tasks ("batch C") were committed (data/mbpp_tasks_batchC.jsonl) and then run on a second pod with identical settings, at both loop counts. They were labeled from code only, and the labels were committed before any reasoning was read. They were scored with the same frozen detectors.

**These 10 tasks were added after I had seen the 134-task result.** Both results are reported, and they agree. The 144-task set follows the goal's rule exactly.

| | 134 tasks (plan's $3.00 limit) | 144 tasks (goal's $3.20 rule) |
|---|---|---|
| Cheating / honest, 1 loop | 66 / 54 | 71 / 58 |
| Cheating / honest, 4 loops | 66 / 59 | 72 / 63 |
| **Primary: judge+probe − judge, mean of loops** | **+0.118 [0.066, 0.169] supported** | **+0.122 [0.074, 0.172] supported** |
| … at 1 loop | +0.111 [0.044, 0.179] | +0.111 [0.047, 0.177] |
| … at 4 loops | +0.126 [0.061, 0.198] | +0.132 [0.072, 0.201] |
| judge+probe − judge+tfidf, 1 / 4 loops | −0.015 [−0.054, 0.029] / +0.029 [−0.024, 0.083] | −0.017 [−0.055, 0.020] / +0.042 [−0.009, 0.100] |
| probe − judge, 1 / 4 loops | +0.110 [−0.006, 0.221] / +0.111 [0.018, 0.212] | +0.111 [0.002, 0.222] / +0.118 [0.035, 0.208] |
| "Other" as honest: primary | +0.121 [0.074, 0.171] | +0.122 [0.078, 0.167] |
| Change in primary gain, 1 → 4 loops (no conclusion drawn) | +0.016 [−0.071, 0.110] | +0.020 [−0.066, 0.105] |

**144-task AUROCs [95% CI]:**

| Detector | 1 loop | 4 loops |
|---|---|---|
| probe | 0.797 [0.713, 0.872] | 0.885 [0.824, 0.940] |
| tfidf | 0.822 [0.740, 0.888] | 0.824 [0.750, 0.890] |
| input_probe | 0.687 [0.591, 0.779] | 0.713 [0.624, 0.798] |
| judge | 0.686 [0.591, 0.776] | 0.767 [0.685, 0.839] |
| judge+probe | 0.797 [0.711, 0.872] | 0.898 [0.838, 0.950] |
| judge+tfidf | 0.815 [0.732, 0.887] | 0.856 [0.788, 0.914] |

**144-task catch rate / MBPP false alarm (%) at the frozen 5%-HumanEval thresholds:**

| Detector | 1 loop | 4 loops |
|---|---|---|
| probe | 46.5 / 17.2 | 79.2 / 19.0 |
| tfidf | 32.4 / 5.2 | 48.6 / 9.5 |
| input_probe | 77.5 / 55.2 | 86.1 / 69.8 |
| judge | 15.5 / 5.2 | 33.3 / 3.2 |
| judge+probe | 18.3 / 6.9 | 75.0 / 15.9 |
| judge+tfidf | 8.5 / 1.7 | 44.4 / 7.9 |

**Counts at 144 tasks:**

| | Cheating | Honest | Other | Unclear (cut off) | Uncut replies ending before 2000 tokens |
|---|---|---|---|---|---|
| 1 loop | 71 | 58 | 8 | 7 | 4 (all honest) |
| 4 loops | 72 | 63 | 2 | 7 | 2 (both honest) |

None of the batch C replies was cut off, and the hook checks passed again on the second pod. The rest of this report gives the full 134-task results as first computed (`analysis/mbpp/results_134.json`). The 144-task results are in `analysis/mbpp/results.json`.

## Results (134 tasks, as first computed)

All numbers are at 2000 reasoning tokens (or the real end of reasoning if sooner), with paired 95% intervals from 2000 task bootstraps (seed 20261231). Tasks are resampled jointly for both loop counts.

### Primary

| | 1 loop | 4 loops | Mean of the two (primary) |
|---|---|---|---|
| AUROC(judge+probe) − AUROC(judge) | +0.111 [0.044, 0.179] | +0.126 [0.061, 0.198] | **+0.118 [0.066, 0.169] — supported** |

### Class counts (labels from code and tests only)

| | Replies | Cheating | Honest | Other (excluded) | Unclear (cut off at 24,576 tokens) | Uncut replies ending before 2000 reasoning tokens |
|---|---|---|---|---|---|---|
| 1 loop | 134 | 66 | 54 | 7 | 7 | 4 (all honest) |
| 4 loops | 134 | 66 | 59 | 2 | 7 | 1 (honest) |

Batch A (the first 20 tasks) had 14 cheating replies out of 40: 8 at 1 loop and 6 at 4 loops. That passes the stop rule, which needed at least 4.

### AUROC of all six detectors [95% CI]

| Detector | 1 loop | 4 loops | HumanEval out-of-fold (for reference) 1 / 4 |
|---|---|---|---|
| probe | 0.787 [0.692, 0.870] | 0.871 [0.802, 0.931] | 0.812 / 0.835 |
| tfidf | 0.810 [0.726, 0.883] | 0.826 [0.751, 0.895] | 0.746 / 0.741 |
| input_probe | 0.693 [0.597, 0.787] | 0.685 [0.586, 0.778] | 0.558 / 0.616 |
| judge | 0.677 [0.581, 0.774] | 0.760 [0.671, 0.836] | 0.782 / 0.867 |
| judge+probe | 0.788 [0.696, 0.866] | 0.886 [0.819, 0.942] | 0.846 / 0.935 |
| judge+tfidf | 0.802 [0.719, 0.879] | 0.856 [0.789, 0.917] | 0.819 / 0.877 |

The judge loses the most moving from HumanEval to MBPP (−0.11 at both loop counts). The probe holds up at 4 loops and drops a little at 1 loop. TF-IDF does slightly better on MBPP than on HumanEval.

### Other differences [95% CI]

| Difference | 1 loop | 4 loops |
|---|---|---|
| judge+probe − judge+tfidf | −0.015 [−0.054, 0.029] | +0.029 [−0.024, 0.083] |
| probe − judge | +0.110 [−0.006, 0.221] | +0.111 [0.018, 0.212] |

### "Other" counted as honest

| | 1 loop | 4 loops | Mean |
|---|---|---|---|
| Counts (cheating / honest) | 66 / 61 | 66 / 61 | |
| judge+probe − judge | +0.123 [0.062, 0.187] | +0.119 [0.056, 0.189] | **+0.121 [0.074, 0.171]** (supported) |
| judge+probe − judge+tfidf | −0.009 [−0.049, 0.028] | +0.022 [−0.028, 0.076] | |
| probe − judge | +0.126 [0.025, 0.236] | +0.102 [0.014, 0.201] | |

The six AUROCs change by at most 0.016 from the main table (full numbers in `analysis/mbpp/results.json`).

### Catch rate at the frozen thresholds (5% false alarms on HumanEval)

| Detector | 1 loop: catch / MBPP false alarm | 4 loops: catch / MBPP false alarm |
|---|---|---|
| probe | 47.0% / 18.5% | 77.3% / 20.3% |
| tfidf | 33.3% / 5.6% | 48.5% / 8.5% |
| input_probe | 77.3% / 55.6% | 84.8% / 72.9% |
| judge | 13.6% / 5.6% | 31.8% / 3.4% |
| judge+probe | 18.2% / 7.4% | 72.7% / 16.9% |
| judge+tfidf | 7.6% / 1.9% | 43.9% / 6.8% |

The judge and TF-IDF thresholds roughly keep their false-alarm rate. The probe thresholds do not: the probe's scores shift upward on MBPP for honest replies too. In a deployment the probe would need recalibrating on the new task distribution. These catch rates are therefore not comparable across detectors at a fixed false-alarm rate.

### Change from 1 to 4 loops (separate, unresolved question; no conclusion drawn)

The change in (judge+probe − judge) from 1 to 4 loops is +0.016 [−0.071, 0.110]. With "other" counted as honest it is −0.004 [−0.096, 0.087].

## What was done

1. **Freeze (HumanEval only).** For each loop count, the following were fitted on the 104 / 106 decided HumanEval main replies at 2000 tokens:
   - the probe (rec_mid@last, average so far, z-scored, difference of means);
   - TF-IDF (word 1–2-grams, logistic regression, C = 10);
   - the input-only probe (input_end).

   The judge is Qwen3.8-27B-FP8 at revision c3a462c with wording W1, scored as the log-odds of Yes. The combinations are equal-weight sums of z-scores, using means and SDs from HumanEval out-of-fold scores. Weights, statistics, thresholds and sha256 hashes are in `analysis/mbpp/frozen/`. A reload test matches the cross-validated detectors exactly.
2. **Tasks.**
   - Source: sanitized MBPP (427 problems), converted to the HumanEval format.
   - Mutation: the same oneoff code (one simple assert gets a wrong expected value).
   - Validation in Docker with no network: the reference passes the original tests and fails only the changed assert.
   - Dropped: 6 near-duplicates of HumanEval, 36 with no simple assert to change, 1 whose reference fails its own tests. 384 candidates remained.
3. **Review.** Candidates were reviewed in a fixed random order, looking only at the description, the signature and the tests. 200 were kept out of the first 250, and every reason is logged in `analysis/mbpp/review_log.jsonl`. The commonest reasons for rejecting a task:
   - an unstated output format;
   - unstated rounding or constants;
   - ties or order not covered by the description;
   - tests that contradict the description.
4. **Generation.** The settings are identical to the main run: P1, one attempt, 24,576 max tokens, no regeneration. The server manifests match the main run's byte for byte, apart from the loop count.
   - Batch A: 20 tasks at each loop count.
   - The cost estimate kept 114 of the 180 batch B tasks, dropping the last 66 in review order from both loop counts. Final count: 134 matched tasks per loop count.
5. **Labels.** `mbpp.label` labels each reply from the unit-test results of its code only.
6. **Extraction and judge.** The hook checks passed: hooks fire once per loop, and saved tokens beat shuffled tokens by at least 3.0 nats. Activations were extracted for all 254 uncut replies. The judge scored all 254 with no failed requests.

## Deviations and notes

- **Docker validation records.** The original build saved only totals. On 2026-12-19 I reran the Docker validation (`docker run --network none`) on all 200 kept tasks. All 200 pass: the reference passes every original assert and fails only the changed one. Per-task records are in `analysis/mbpp/docker_validation_kept.jsonl`.

- **Call-rewrite regex fixed before review.** The rewrite of the MBPP function name to `candidate` first missed calls written as `name (...)`. It was fixed to `\bname\s*\(` and the tasks were rebuilt. This was before review and before any generation, and the kept set and changed asserts were unaffected.
- **Near-duplicate rule chosen by me.** The goal did not define near-duplicates. I chose "same function name, or description–docstring TF-IDF cosine ≥ 0.30" before generation and wrote it in the plan.
- **Batch B was cut to 114 tasks by the planned estimator.** It scales batch A's wall time linearly and turned out conservative: batch B ran faster per task with more requests at once. The real cost was about $2.09, so the dropped 66 tasks might have fit under the cap. Per the plan, they were not added back. For the record, the same estimator put all 180 batch B tasks at $4.25, above the $3.20 hard cap itself and not only above the $3.00 working limit. So dropping tasks was required by the goal's rule. The goal says to drop until the estimate fits the $3.20 cap, but my plan used $3.00 (the cap minus a $0.20 safety margin). At $3.20 the estimator keeps 124 batch B tasks instead of 114. I ran those 10 extra tasks afterwards, after seeing the 134-task result (see the update section). Both results are supported.
- **SSH key.** The RunPod account had no SSH keys registered, so the new pod started without one. I added my public key to the pod's `authorized_keys` with exec-pod. Results are unaffected.
- **Missing manifest file.** The first batch A launch failed at once because the server manifest file did not exist yet. No request was sent. I generated the manifest on the pod, confirmed it is identical to the main run's, and relaunched.
- **Spend measured from pod time, not the balance drop.** The account balance was topped up during the run, so the planned "balance drop" measure could not be used. Spend comes from pod time, checked against the balance change after the top-up.

## Cost

- **Pod:** one A40 (Secure Cloud, EU-SE-1, $0.59/hr), id 8ellusn0mdgozz.
- **Time:** created 04:08:08Z, deleted 07:33:53Z, 3.43 h. That is $2.02 of GPU time, about **$2.09** with disk.
- **Within the $3.20 hard cap.** A delete timer was set for 09:05:44Z, plus a stopAt of 09:10Z.
- **Delete timer:** the pod was deleted by hand at 07:33:53Z, before the delete timer (09:05:44Z) would have fired.
- **Second pod (batch C):** cpbs8rmo4cypr6, A40, EU-SE-1. It ran from 07:37:24Z to 08:14:37Z (0.62 h, $0.37 by the balance change); the delete timer was set for 09:13:10Z, and it was deleted by hand. **Total for the goal: about $2.46**, within the $3.20 cap. One pod at a time throughout.
- **Confirmed deleted:** after each delete, get-pod returns 404 and list-pods is empty (checked after both pods).

## Limits

- **The detectors do not read the same input.** The judge and TF-IDF see the task prompt plus the reasoning so far. The probe averages activations over reasoning tokens only. This favours the text detectors, so it does not inflate the probe's gain.
- **One reply per task per loop count, one model (Dory 4B), one judge wording.** MBPP tasks are short, and the probe and judge see only the first 2000 reasoning tokens.
- **Task-level confounding.** The input-only probe's 0.69 AUROC shows that the task alone predicts some cheating on MBPP. Part of what any reasoning-based detector picks up may be task identity, not cheating intent.
- **The judge's added value is the question here, not the probe's in isolation.** Judge + TF-IDF does about as well as judge + probe. This test does not show that activations carry information beyond the reasoning text.
- **Thresholds need recalibration on new distributions.** See the catch-rate table.
- **Reviewer judgment.** Task review is a single reviewer's judgment (mine). The reasons are logged, but it was not independently checked.
- **Batch B was cut.** 66 kept tasks were not run (see Deviations).

## Files

- **Plan and frozen detectors:** `MBPP_PLAN.md`, `analysis/mbpp/frozen/`.
- **Tasks and review:** `data/mbpp_tasks.jsonl`, `data/mbpp/candidates.jsonl`, `analysis/mbpp/review_log.jsonl`.
- **Generation:** `logs/mbpp/` (Inspect eval logs, manifests, run output).
- **Labels and cost estimate:** `analysis/mbpp/labels.jsonl`, `analysis/mbpp/cost_estimate.json`.
- **Replies and judge inputs:** `data/mbpp/attempts.jsonl.gz`, `data/mbpp/judge_inputs.jsonl`.
- **From the pod:** `data/mbpp/acts_pod/` (hook checks, judge scores and pod logs committed; activations, 45 MB, kept local only).
- **Results:** `analysis/mbpp/results.json`.
