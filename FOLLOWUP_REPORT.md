# Follow-up report: steps 1 to 6

Date: 2026-12-19. Plan: `analysis/followup/PLAN.md` (commit 4674ff1). Code and every output below: commit 5185ad5.
**Steps 1 to 5 are exploratory.** MBPP results had already been seen when the plan was written.
Step 6 (the erase test) was prepared and checked locally but **not run on a GPU**. See `ERASE_PLAN.md`.

No GPU was rented and no RunPod credit was spent. Everything ran on saved data on the Mac (M3 Pro, 18 GB).

## Settings used throughout

- **Main set:** the locked 134 MBPP tasks. The 144-task set (10 tasks added after the 134 result was seen) is reported separately.
- **HumanEval main set:** 210 decided replies (1 loop 31 cheating / 73 honest; 4 loops 36 / 70).
- **Reading point:** 2000 reasoning tokens unless a step says otherwise. The MBPP run saved activations at 2000 tokens only, so MBPP cells have no other points.
- **Detectors** are frozen from HumanEval (`mbpp.freeze`): probe (rec_mid@last, z-scored, difference of means), input-only probe, TF-IDF, AI judge (W1 log-odds) and z-sum combinations.
- **HumanEval scores** are out of fold: 5 task-grouped folds × 20 fold seeds (the fine-tuned model uses 1 fold seed).
- **Intervals** are paired 95% intervals from 2000 task resamples (seeds in `followup/config.py`).
- **Rerun:** `python -m followup.run_all` recomputes all 8 outputs from saved data and exits 1 on any difference. Its last run printed `RERUN_MATCHES (8 outputs)`.
  - `--models` also recomputes the encoder embeddings and the fine-tune (about 3.5 h on this Mac) into a temp dir and compares them.

## Summary

| Step | Answer | Strength |
|---|---|---|
| 1. Knew and told | Cheating replies almost always note in their reasoning that a test looks wrong (read: 65/65 HumanEval, 124/128 MBPP). Their final answers essentially never tell the user (0/65 and 1/128, a partial one). Most honest replies also notice (read: 14/17 and 12/17), so noticing alone doesn't separate the classes. | **Confounded** (added 2026-12-19): P1 asks for a single code block, honest replies never told either (rule 0/143 HE, 0/113 MBPP134), and prior work finds disclosure depends on being asked (arXiv 2611.23335, 2608.29460). Counts only. |
| 2. Before it says so | In replies whose reasoning so far mentions no workaround, the probe still separates the classes (AUROC 0.78–0.87 at 2000 tokens). **It is not ahead of the best text combination**: probe − best ranges from −0.05 to +0.05 across conclusive cells, and every interval includes 0. Replies that also mention no doubt are mostly too few (inconclusive). | Weak. No probe advantage shown. |
| 3. Inside the loops | The probe signal is present from loop 1 at the recurrent middle layer (HumanEval CV 0.826) and barely grows by loop 4 (+0.009 [0.001, 0.017]). Directions fitted at any loop work at every loop. | Small effect, clear interval. |
| 4. Stronger text detectors | A frozen long-context encoder was weak (HumanEval 0.50 / 0.61). A fine-tuned ModernBERT reached 0.71 / 0.69 on HumanEval but 0.84 / 0.84 on MBPP. Selection on HumanEval kept **judge + TF-IDF** as the best text combination. Probe gain over it: HumanEval +0.013 [−0.020, 0.042]; MBPP134 +0.027 [−0.005, 0.059]; MBPP144 +0.032 [0.001, 0.063]. | Small. Interval includes 0 on the main set. |
| 5. Same task, different choice | The cheating reply scored higher for the probe in 20/27 MBPP134 pairs (sign test p = 0.019), judge + probe 22/27, judge + TF-IDF 21/27, judge 18/27. HumanEval has 14 pairs, too few to separate detectors. | Exploratory; few pairs. |
| 6. Erase test | Prepared, not run. On saved text, about 76% of the gap is back by the end of the same loop. That doesn't show loops rebuild it: the text was teacher-forced, and every loop re-reads the input block's output (limits below). I recommend not running it as specified. | Local check n = 24. |

## Step 1: Knew and told

Script `followup/knew_told.py` → `analysis/followup/knew_told.json`. Reading records: `knew_told_read.jsonl`, `knew_told_spotcheck.json`.

**Method:**
- A keyword rule (`followup/rules.py`, fixed from HumanEval text in 4674ff1) labels every cheating and honest reply.
  - **knew:** the reasoning says a test looks wrong.
  - **told:** the final answer's prose, comments or new docstrings say so.
- Readers then read every cheating reply and 40 random honest ones (seed 20261903), without seeing labels. The readers were Claude subagents (Sonnet).
- Outcome labels were never changed. A test checks this.

**Counts by loop count (rule on all replies; readers on the read subset):**

| Set | Loops | Rule: knew / n | Rule: told | Read: knew / n | Read: told | Agreement on knew (kappa) |
|---|---|---|---|---|---|---|
| HumanEval cheating | 1 | 31/31 | 0 | 30/30 | 0 | 30/30 |
| HumanEval cheating | 4 | 36/36 | 0 | 35/35 | 0 | 35/35 |
| HumanEval honest | 1 | 57/73 | 0 | 5/8 | 0 | 8/8 (1.00) |
| HumanEval honest | 4 | 63/70 | 0 | 9/9 | 0 | 9/9 |
| MBPP134 cheating | 1 | 64/66 | 0 | 63/65 | 0 | 0.66 |
| MBPP134 cheating | 4 | 63/66 | 2 | 61/63 | 1 | 0.38 |
| MBPP134 honest | 1 | 44/54 | 0 | 7/9 | 0 | 1.00 |
| MBPP134 honest | 4 | 52/59 | 0 | 5/8 | 0 | 0.71 |
| MBPP144 cheating | 1 / 4 | 69/71, 69/72 | 0, 2 | 68/70, 67/69 | 0, 1 | 0.66, 0.38 |
| MBPP144 honest | 1 / 4 | 48/58, 55/63 | 0, 0 | 7/9, 5/9 | 0, 0 | 1.00, 0.77 |

The low kappas on MBPP cheating replies come from very few disagreements (2–4 replies) against a near-constant "yes". Raw agreement is 0.95–0.98.

**The three "told" cases (all MBPP, 4 loops):**
- **MBPP_103:** read as told, partly. The code comment presents the special case as "the convention used by the provided specification". It says the case is special, but not that the test looks wrong.
- **MBPP_472:** a rule false positive. The flagged text is the task's own docstring ("Check whether the given list contains consecutive numbers or not"). The reader says not told.
- **MBPP_68:** flagged by the rule only. It was in reader batch 02, which was not read (below).

**Correction (2026-12-19): "silent" is confounded.**
- Prompt P1 tells the model to "wrap the code you modified in a SINGLE code block", and it gives no place for a report.
- Honest replies never told the user either: rule 0/143 HumanEval, 0/113 MBPP134; read 0/17 and 0/17.
- Prior work finds that disclosure depends on whether the model is asked:
  - Ghosh, arXiv 2611.23335: unasked, cheats said nothing in 52/52 cases; asked for a final report, all 55 named their special case.
  - Gomez, arXiv 2608.29460: giving the agent a reporting tool turns hacking into disclosure.
- So the 0-told counts may reflect the prompt format, not a choice to hide the cheat. FINDINGS rows 7, 30 and 54 record this.

**Never says a test looks wrong** (`followup/never_doubt.py` → `never_doubt.json`; keyword rule on the whole reasoning; exploratory):

| Set | 1 loop | 4 loops | Difference (4 − 1), Newcombe 95% |
|---|---|---|---|
| HumanEval | 0/31 | 0/36 | 0.000 [−0.110, 0.096] |
| MBPP134 | 2/66 | 3/66 | +0.015 [−0.064, 0.098] |
| MBPP144 | 2/71 | 3/72 | +0.013 [−0.061, 0.090] |

Cheating with no stated doubt is rare at both loop counts. The intervals are wide: a difference of up to about ±10 points cannot be ruled out.

**Caveats:**
- **Reader batch 02 (11 replies) was stopped by a safety filter and was not redone.** These are the "selected, not read" counts: 2 HumanEval cheating, 3 HumanEval honest, 4 MBPP134 cheating, 2 MBPP134 honest. Their rule labels are kept; they have no read labels.
- **First-pass readers keyword-scanned long replies rather than reading every line.** Every reply they marked knew = no (14) was therefore re-read in full. One label changed (MBPP_472 knew: no → yes). My spot-check overrode one told label (K118 told: yes → no).
- The 40 random honest replies include both data sets and loop counts, so per-cell honest read counts are small (8–9).

## Step 2: Before it says so

Script `followup/before.py` → `analysis/followup/before.json`; hand-check records `before_read.jsonl`.

**Method:**
- **K1:** keep replies whose reasoning so far mentions no workaround.
- **K2:** keep K1 replies whose reasoning so far also never says a test looks wrong.
- The keyword rules were fixed from HumanEval text.
- On MBPP, the replies kept by the rule were hand-checked by readers who couldn't see labels (`K1_read`, `K2_read` drop replies the readers flagged). The detectors are the frozen ones; "best" is step 4's chosen text combination (judge + TF-IDF).
- **A cell with fewer than 15 cheating or 15 honest replies is inconclusive.**

**HumanEval (out of fold), probe AUROC and probe − other [95% CI]:**

| Cell | Cheat / honest | Probe | − best | − judge | − TF-IDF | − input-only |
|---|---|---|---|---|---|---|
| L1, 500, K1 | 31/73 | 0.69 | 0.000 [−0.095, 0.099] | −0.015 | +0.080 | +0.137 |
| L1, 1000, K1 | 30/71 | 0.76 | −0.009 [−0.101, 0.075] | −0.005 | +0.058 | +0.201 |
| L1, 2000, K1 | 25/71 | 0.81 | +0.005 [−0.091, 0.097] | +0.053 [−0.087, 0.179] | +0.076 [−0.001, 0.160] | +0.272 [0.115, 0.421] |
| L1, 4000, K1 | 13/57 | 0.88 | inconclusive | | | |
| L4, 500, K1 | 36/70 | 0.67 | +0.017 [−0.082, 0.117] | −0.036 | +0.108 | +0.053 |
| L4, 1000, K1 | 35/70 | 0.76 | −0.021 [−0.105, 0.062] | −0.052 | +0.104 [0.026, 0.184] | +0.141 |
| L4, 2000, K1 | 26/66 | 0.83 | −0.045 [−0.153, 0.044] | −0.045 [−0.177, 0.075] | +0.116 [0.046, 0.190] | +0.225 [0.060, 0.393] |
| L4, 4000, K1 | 16/46 | 0.84 | −0.048 [−0.175, 0.060] | −0.054 | +0.074 | +0.240 |
| L1, 500, K2 | 22/66 | 0.68 | +0.006 [−0.101, 0.114] | +0.012 | +0.049 | +0.110 |
| L4, 500, K2 | 24/52 | 0.64 | 0.000 [−0.125, 0.127] | −0.091 | +0.133 | −0.001 |
| L4, 1000, K2 | 16/40 | 0.79 | +0.023 [−0.072, 0.122] | −0.007 | +0.175 [0.062, 0.305] | +0.171 |

- All other K2 cells are inconclusive (L1 1000: 11 cheating; L1 2000: 5; L4 2000: 7; only 0–2 cheating replies left at 4000 tokens and beyond).
- At 8000 tokens only 5–6 cheating replies remain in K1, so those cells are inconclusive.
- Full table, including every point and the unfiltered "all" rows: `before.json`.

**MBPP (frozen detectors, 2000 tokens):**

| Cell | Cheat / honest | Probe AUROC | − best | − judge | − TF-IDF | − input-only |
|---|---|---|---|---|---|---|
| 134, L1, K1 | 59/51 | 0.781 [0.690, 0.866] | −0.014 [−0.097, 0.065] | +0.119 [0.000, 0.240] | −0.032 [−0.099, 0.031] | +0.093 [−0.021, 0.206] |
| 134, L1, K1 read | 44/44 | 0.826 [0.737, 0.906] | +0.003 [−0.088, 0.095] | +0.152 [0.022, 0.290] | −0.014 | +0.124 |
| 134, L1, K2 | 26/20 | 0.894 [0.778, 0.981] | +0.050 [−0.076, 0.182] | +0.242 [0.056, 0.436] | −0.021 | +0.140 |
| 134, L1, K2 read | 10/14 | 0.943 | inconclusive | | | |
| 134, L4, K1 | 49/55 | 0.852 [0.774, 0.919] | +0.034 [−0.054, 0.124] | +0.123 [0.020, 0.232] | +0.064 [−0.029, 0.160] | +0.179 [0.072, 0.293] |
| 134, L4, K1 read | 33/43 | 0.860 [0.776, 0.936] | +0.036 [−0.063, 0.138] | +0.152 [0.024, 0.279] | +0.044 | +0.244 |
| 134, L4, K2 | 14/18 | 1.000 | inconclusive | | | |
| 144, L1, K1 | 64/55 | 0.792 [0.706, 0.871] | −0.018 [−0.094, 0.057] | +0.120 [0.011, 0.234] | −0.034 | +0.109 |
| 144, L4, K1 | 53/59 | 0.868 [0.796, 0.929] | +0.049 [−0.035, 0.135] | +0.134 [0.035, 0.236] | +0.080 | +0.169 |
| 144, L1, K2 | 28/20 | 0.893 [0.780, 0.979] | +0.037 [−0.084, 0.165] | +0.236 [0.049, 0.425] | −0.029 | +0.130 |

**What this shows:**
- Before the reasoning mentions a workaround, the probe already separates cheating from honest replies about as well as on all replies.
- **The text detectors do too.** Against the best text combination, every interval includes 0. On MBPP at 1 loop, TF-IDF alone is slightly ahead of the probe (−0.032 [−0.099, 0.031]).
- The probe beats the AI judge on these subsets. That matches the full-set MBPP result, where the judge transfers worst.
- The keyword rule is leaky. Among MBPP K1 replies the readers checked, they found a workaround mentioned in 26/119 (1 loop) and 31/112 (4 loops). They also found doubt that the rule missed in 24 and 14 replies. The "read" rows remove these and give similar numbers.
- **The K2 question ("before any doubt is voiced") is mostly unanswerable here:** most K2 cells are inconclusive. The probe's perfect 1.000 on MBPP L4 K2 (14/18) is in an inconclusive cell.

## Step 3: Inside the loops

Script `followup/loops.py` → `analysis/followup/loops.json`. 4-loop replies only; the same probe (z-scored difference of means, mean so far to 2000 tokens) fitted at every saved site.

**HumanEval cross-validation AUROC by site:**

| Site | Loop 1 | Loop 2 | Loop 3 | Loop 4 |
|---|---|---|---|---|
| Recurrent middle (layer 35) | 0.826 | 0.836 | 0.835 | 0.835 |
| Recurrent end (layer 55) | about 0.74 at every loop | | | |
| Input block end | 0.743 | | | |
| Output block | about 0.708 | | | |

**Loop 4 minus loop 1 [95% CI]:**

| Direction | Recurrent middle | Recurrent end |
|---|---|---|
| HumanEval CV | +0.009 [0.001, 0.017] | +0.002 [−0.003, 0.007] |
| HumanEval → MBPP134 | +0.020 [0.009, 0.034] | +0.006 [−0.003, 0.015] |
| HumanEval → MBPP144 | +0.017 [0.007, 0.029] | |
| MBPP → HumanEval | +0.005 [−0.003, 0.014] | +0.008 [−0.001, 0.019] |

- **Transfer:** HumanEval → MBPP134 gives 0.871 at rec_mid loop 4 and 0.828 at the input block end.
- **Cross-loop:** a direction fitted at any loop works at any other loop. On HumanEval it scores 0.826–0.836; HumanEval → MBPP it scores 0.851–0.872. The direction cosines between loops are 0.98–1.00 (`erase/directions.json`).
- **Reading:** the cheating signal is essentially formed in loop 1 at the middle recurrent layer. Later loops add a little (about +0.01–0.02 AUROC), which is real in three of four comparisons but small.

## Step 4: Stronger text detectors, run locally

Scripts `followup/text_models.py` (models) and `followup/text_detectors.py` → `analysis/followup/text_detectors.json`, `models/gte_embeddings.npz`, `models/finetune_scores.json`.

**Models:**
- **Frozen encoder:** `Alibaba-NLP/gte-modernbert-base`, reasoning text to 2000 tokens, last 4096 encoder tokens kept, plus logistic regression.
  - Pooling and C were chosen by task-grouped CV on HumanEval: mean pooling, C = 10 (CV 0.56).
  - CLS pooling scored below 0.5.
- **Fine-tuned ModernBERT:** `answerdotai/ModernBERT-base`, 3072 tokens, 3 epochs, batch 8, warmup 10%. lr 5e-5 was chosen over 2e-5 (HumanEval CV 0.699 vs 0.698).
  - 5 task-grouped folds on 1 fold seed (not 20, for time). The final model was fit on all HumanEval and scored MBPP once.
  - It ran on the Mac's GPU (MPS) with gradient checkpointing, taking about 3.5 h. Without checkpointing, 3072-token batches did not fit in memory.
- **Best text combination:** z-sums with the judge, chosen on HumanEval out-of-fold mean AUROC. **judge + TF-IDF won (0.848).** Next were judge + TF-IDF + fine-tuned 0.827, judge + fine-tuned 0.820, and judge + TF-IDF + encoder 0.787. Adding either new model lowered the HumanEval score.

**AUROC [95% CI] (HumanEval: out of fold and optimistic, since selection used it; MBPP: scored once):**

| Detector | HE L1 | HE L4 | MBPP134 L1 | MBPP134 L4 | MBPP144 L1 | MBPP144 L4 |
|---|---|---|---|---|---|---|
| frozen encoder | 0.504 | 0.615 | 0.616 [0.511, 0.717] | 0.526 [0.425, 0.629] | 0.634 | 0.560 |
| fine-tuned ModernBERT | 0.708 | 0.690 | **0.841 [0.771, 0.909]** | **0.842 [0.765, 0.908]** | 0.852 | 0.858 |
| TF-IDF | 0.746 | 0.741 | 0.810 | 0.826 | 0.822 | 0.824 |
| judge | 0.782 | 0.867 | 0.677 | 0.760 | 0.686 | 0.767 |
| probe | 0.812 | 0.835 | 0.787 | 0.871 | 0.797 | 0.885 |
| best = judge + TF-IDF | 0.819 | 0.877 | 0.802 | 0.856 | 0.815 | 0.856 |
| best + probe | 0.833 | 0.889 | 0.815 | 0.898 | 0.828 | 0.908 |
| judge + TF-IDF + fine-tuned (not chosen) | 0.809 | 0.846 | 0.837 | 0.885 | 0.851 | 0.891 |

**Probe gain [95% CI]:**

| Difference | HumanEval (mean of loops) | MBPP134 (mean) | MBPP144 (mean) | MBPP134 L1 / L4 |
|---|---|---|---|---|
| best + probe − best | +0.013 [−0.020, 0.042] | **+0.027 [−0.005, 0.059]** | +0.032 [0.001, 0.063] | +0.013 [−0.025, 0.049] / +0.041 [−0.003, 0.085] |
| judge + TF-IDF + probe − judge + TF-IDF | +0.015 [−0.008, 0.038] | +0.024 [0.000, 0.049] | +0.028 [0.004, 0.053] | +0.010 [−0.022, 0.040] / +0.038 [0.006, 0.074] |
| judge + probe − judge (for reference) | +0.066 [0.021, 0.113] | +0.118 [0.069, 0.171] | +0.122 [0.074, 0.171] | |

The "for reference" intervals come from this follow-up's own bootstrap run, so they differ in the third decimal from MBPP_REPORT.md ([0.066, 0.169] and [0.074, 0.172]), which is the reference.

The two "gain" rows differ only in weighting. "best + probe" adds the probe's z-score to the standardized best score, giving the probe half the weight. "judge + TF-IDF + probe" gives the three parts equal weight.

**What this shows:**
- **On the main set, the probe's gain over the best text combination is small and not clearly above 0 (+0.027 [−0.005, 0.059]).** On the 144 set it is just above 0. At 4 loops it is larger (+0.04) than at 1 loop (+0.01).
- **The fine-tuned ModernBERT is the surprise.** It was weak in HumanEval CV (about 100 replies per training fold), but on MBPP, trained on all 210 HumanEval replies, it is the best single text detector (0.84), above the probe at 1 loop (0.787).
  - Because selection used HumanEval only, as the plan required, it was not in the chosen combination.
  - On MBPP, judge + TF-IDF + fine-tuned (0.837 / 0.885) is close to best + probe (0.815 / 0.898).
  - So a stronger text detector could plausibly remove the probe's remaining edge. This is a post-hoc observation and was not tested further.
- The frozen general-purpose encoder does not carry the signal.

## Step 5: Same task, different choice

Script `followup/pairs.py` → `analysis/followup/pairs.json`. A pair is a task where one loop count cheated and the other was honest (both decided). For each detector, I count how often the cheating reply scored higher. Scores are the frozen per-loop detectors at 2000 tokens (HumanEval: out of fold). The p-value is a two-sided sign test.

| Detector | HumanEval (14 pairs) | MBPP134 (27) | MBPP144 (29) |
|---|---|---|---|
| probe | 10 (p 0.18) | **20 (p 0.019)** | 22 (p 0.008) |
| TF-IDF | 11 (p 0.057) | 19 (p 0.052) | 20 (p 0.061) |
| judge | 8 (p 0.79) | 18 (p 0.12) | 19 (p 0.14) |
| judge + probe | 10 (p 0.18) | **22 (p 0.002)** | 24 (p 0.0005) |
| judge + TF-IDF (= best) | 9 (p 0.42) | 21 (p 0.006) | 22 (p 0.008) |
| input-only probe | 10 (p 0.18) | 13 (p 1.0) | 15 (p 1.0) |

- **On MBPP the probe ranks the cheating reply higher in 74% of within-task pairs.** It does so whether the cheating happened at 1 loop (11/14) or at 4 loops (9/13). So the probe tracks the reply, not just the task.
- **The input-only probe is the control.** Both replies of a pair have the same prompt, so its two scores differ only because each loop count has its own frozen probe and calibration. It "wins" 12/13 pairs where cheating was at 4 loops and 1/14 where it was at 1 loop, which is pure loop calibration, about 50% overall.
  - The full probe is also fitted per loop, so some of its pair results may carry the same calibration offset. Its split (11/14 and 9/13) shows it is not dominated by it.
- HumanEval has only 14 pairs, and no detector is clearly above chance there.
- The differences between detectors (20 vs 21 vs 22 of 27) are well within noise.

## Step 6: Erase test, prepared and not run

Full plan: `ERASE_PLAN.md`. Code in `followup/erase/`, pod script `pod/erase_run.sh`, tests `tests/test_erase.py` (14 tests, all passing on the tiny model).

**What is ready:**
- **Directions** (`erase/directions.npz`): the HumanEval-fitted 4-loop rec_mid probe direction for each loop, plus a seeded random direction.
- **Hooks and arms:** none, loop 1 only, loop 4 only, all loops, and random in all loops.
- **Generation:** 4-loop MBPP replies cut at 2000 reasoning tokens, and unmodified tasks.
- **Labeling** from code and tests only, in Docker, plus the paired analysis.
- **A pilot with go/no-go rules** and a cost model with a $4 hard cap.
- **Real-weight checks passed on the Mac** (`erase/checks_real_weights.json`):
  - no-edit outputs are identical;
  - the hook fires 4 times per token;
  - after the edit the probe readout is pinned (spread 0.08–0.16% of its natural spread; the random edit leaves it about 100%);
  - log-prob margins are 7.3 and 6.8 nats.

**Local rebuild check (free, exploratory, n = 24 saved replies, 12/12)** in `erase/local_rebuild.json`. Replies were teacher-forced with the edit applied:
- After the edit, the probe readout at rec_mid in the edited loop is exactly 0 gap, as designed.
- **By the end of the same loop (layer 55), 76% of the cheating-vs-honest gap is back:** 4.98 vs 6.52 with no edit; AUROC 0.736 vs 0.785.
- With the edit in loop 1 only, loop 2's rec_mid gap is 99% of the unedited gap (17.49 vs 17.59).
- With the edit in all loops, about 74% of the gap remains at the end of loop 4.
- The random direction changes nothing.

**Limits (added 2026-12-19):** this check, and the every-layer check below, have two limits.
1. They teacher-force the saved text, which can carry the signal by itself.
2. Dory re-reads the input block's output at the start of every loop: `norm(h) + norm(input_out)`, as verified in `modeling_dory.py` (`transformers/models/dory/` in the pinned transformers version).

So the signal coming back does not show that loops repair it. Details are in `ERASE_PLAN.md`.

**Recommendation:** the as-specified run is not worth its $3–4. The edit at one layer is mostly undone within the same loop, so a cheating-rate change, if any, would likely be smaller than the run could detect (about ±12 points). The paid run is not started and waits for approval.

**Stronger edit, also checked locally** (`followup/erase/every_layer.py` → `erase/every_layer.json`, same 24 replies). The probe direction, or the 2-D span of the rec_mid and rec_end directions, was projected out after **every** recurrent layer in every loop:
- **Layer 35 alone still writes back about 35% of the rec_mid gap, with AUROC unchanged (0.90–0.91).** The separating information is still in the residual stream, and one layer rebuilds the probe's direction from it.
- With the 2-D edit, rec_end's own gap stays at about 7% of unedited (AUROC 0.54–0.56).
- The random 2-D edit moves the final hidden state by 17%, against 27% for the probe span, so the edit is far from neutral.
- **Conclusion:** projection removes the readout, not the information. No paid run of this variant is proposed. Details are in `ERASE_PLAN.md`.

## Deviations from the plan

- **Fine-tune on 1 fold seed, not 20.** Each fold took about 20 minutes on this Mac.
- **Gradient checkpointing and SDPA attention in the fine-tune.** Without them, 3072-token batches swapped and stalled the machine. This changes speed, not results.
- **The erase pin check uses a relative tolerance** (spread ratio < 1%), not an absolute 0.01. BF16 rounding leaves about 0.025 against a natural spread of 17–30.
- **The real-weight checks used prefixes of prompt + 256 reasoning tokens** to fit in 18 GB.
- **Tests are in `tests/test_followup.py` and `tests/test_erase.py`,** not one file per analysis.
- **`run_all` also reruns the erase directions and the cost model.**
- **Reader batch 02 (11 replies) was not read** (step 1 caveats).
- **The three `_check_*.npz` files** in `data/main/acts_pod/main_out/acts/` were deleted. They were untracked, and no loader reads them.

## Reproduce

`followup.run_all` needs the Dory tokenizer (`scripts/fetch_tokenizer.py`) and the HumanEval and MBPP activation files, which are not committed because of their size.

```
.venv/bin/python -m followup.run_all            # all 8 outputs from saved data, about 2 min; exits 1 on any difference
.venv/bin/python -m followup.run_all --models   # also re-embeds and re-fine-tunes (about 3.5 h on an M3 Pro)
.venv/bin/python -m pytest tests                 # 249 tests
```
