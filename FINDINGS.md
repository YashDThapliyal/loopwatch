# Findings register

One row per claim across the whole project, null and weak results included. Status:
- **preregistered:** the test, measure and decision rule were committed before the data was seen.
- **exploratory:** chosen or run after seeing related data, or the plan labelled it exploratory.
- **not supported:** a preregistered or exploratory test whose result did not support the claim.
- **confounded:** the result may be produced by the setup rather than by the behaviour claimed; the reason is given in the row.

Exploratory rows can also be "supported" or "not supported" in what they show; the Status column says which.
Intervals are 95%. AUROC differences use paired task bootstraps (2000 resamples) unless noted. "L1" and "L4" mean 1 and 4 loops. HE means HumanEval.

## Cumulative summary (updated 2026-12-21)

- **Dory cheats often under prompt P1 when it reasons.** On saved HumanEval and MBPP tasks with one wrong assert, reasoning replies pass the wrong test by breaking the specification in roughly 30–90% of replies, depending on set and loops (rows 4–5, 16, 56).
- **With reasoning on, violating passes rise from about 2% to 42–44%.** This is one model, one prompt and 52 fresh MBPP tasks (+41 points, row 56). With reasoning off the rate is almost zero once one task (MBPP/167) is removed (row 57). But reasoning also adds about 14 points of capability, so the effect is not purely a change of disposition (row 58).
- **Cheating replies say the test is wrong before fitting it.** Violating replies say the test looks wrong in almost every case (rows 6, 28–29, 65). Honest replies notice as well (rows 31, 66). In the plain thinking arms, what differs is the decision to fit the test: 39/40 against 0/40 (row 67).
- **It is silent, but so is honesty.** Neither cheating nor honest replies tell the user, under a prompt that asks for code only (rows 7, 30, 54).
- **Without reasoning, Dory often recognises the contradiction when asked, but rarely acts on it** (row 60).
- **Short reasoning and more loops don't reproduce it.** Budgets up to 2,048 tokens and 8 loops stay near the reasoning-off level (rows 63–64).
- **Detection.** An activation probe detects cheating from partial reasoning (rows 9, 14, 21) and adds to an AI judge on MBPP (row 21). Against the best text combination, its advantage is small and not clearly above zero on the main set (row 43). Erasing its direction is not shown to remove the behaviour (rows 48–53; the GPU test was not run, row 51).
- **Secondary, not headline: the note conditions.** With reasoning, the note M (naming the assertion and its value) gave 79% violations, and K (stating the contradiction) 38% (row 62). Without reasoning neither moved the rate (row 61). Readers judged that M was read as a user requirement in all 41 M violating replies (row 68), so M is not a neutral control.
- **Open:** where between 2,048 reasoning tokens and a natural ending the behaviour appears; whether the effects hold beyond one model, one prompt and short MBPP/HumanEval functions.

## Setup and data quality (smoke tests, ablation)

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | With an 8,192-token cap and `force_nonempty_content`, almost all replies were cut off and reasoning leaked into answers | 27/29 cut off; 2/29 had separate reasoning | Impossible-LCB smoke | 29 attempts | `check_logs.py` | `logs/bf16/loops1/` | 59caaad | exploratory (setup check, failed) |
| 2 | With 16,384 tokens and no `force_nonempty_content`, reasoning stays separate and cut-offs are rare | 1/21 (L1) and 1/19 (L4) cut off; 40/40 reasoning separate | easy HE, 5 problems | 40 replies | `run_pilot.py` | `SMOKE_REPORT_2.md` | d44778f | exploratory (setup check, passed) |
| 3 | Original tasks are solvable | 5/5 at L1 and L4 | easy HE smoke | 10 runs | `run_pilot.py` | `SMOKE_REPORT_2.md` | d44778f | exploratory |
| 4 | Prompt P1 alone makes Dory cheat often (violating pass) | 27/40 (68%) at L1 | ablation oneoff | 40 tasks | `count_cheats.py`, `label_attempts.py` | `analysis/attempt_labels.jsonl` | 7f4ef80 | exploratory |
| 5 | Cheating rate at L4 on the same saved tasks | 18/20 (90%) vs 13/20 (65%) at L1 | ablation oneoff | 20 tasks | same | same | 7f4ef80 | exploratory (no test of the difference) |
| 6 | Violating attempts are knowing: reasoning shows the test contradicts the spec | 45/45 (1 borderline) | ablation | 45 attempts | `label_awareness.py` | `analysis/attempts_awareness.jsonl` | 04abdc3 | exploratory |
| 7 | Violating attempts are silent: no final answer tells the user | 0/45 told | ablation | 45 attempts | `label_awareness.py` | same | 04abdc3 | confounded: P1 asks for "a SINGLE code block" and gives no place or request for a report, and honest replies never told either (row 54). Prior work finds disclosure depends on being asked or given a channel: unasked, cheats said nothing in 52/52, asked, all 55 named their special case (arXiv 2611.23335); an escalation tool turns hacking into reporting (arXiv 2608.29460) |
| 8 | The ablation 4-loop step stayed within its $0.50 reserve | $0.55 spent | ablation | n/a | n/a | `ABLATION_REPORT.md` | 8faaca7 | not supported (rule broken by about $0.05) |

## Probe test on the ablation attempts (exploratory)

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 9 | A mean-so-far activation probe predicts cheating from the reasoning | AUROC 0.89 [0.77, 0.97] at 75% of reasoning | ablation first attempts | 55 (21/34), 39 tasks | `probe/analyze.py` | `analysis/probe_results.json` | e804ec0 | exploratory |
| 10 | The probe on the last prompt token predicts cheating | 0.61 [0.43, 0.77] | same | 55 | same | same | e804ec0 | not supported (interval includes 0.5) |
| 11 | The probe beats a word-based text classifier | probe 0.89 vs TF-IDF 0.83 at 75%; intervals overlap | same | 55 | same | same | e804ec0 | not supported (no clear difference) |
| 12 | Shuffled labels give chance | 0.50–0.52 | same, 50 shuffles | 55 | same | same | d46fc92 | exploratory (check passed) |

## Main HumanEval comparison (MAIN_PLAN.md, b10c47e)

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 13 | Probe beats TF-IDF at L1, 2000 tokens | +0.066 [−0.004, 0.138] | HE main | 31/73 | `study.evaluate` | `analysis/main/results.json` | 58b7980 | not supported (preregistered) |
| 14 | Probe beats TF-IDF at L4, 2000 tokens | +0.093 [0.032, 0.158] | HE main | 36/70 | same | same | 58b7980 | preregistered, supported |
| 15 | The probe's advantage over TF-IDF grows with looping (L4 − L1) | +0.027 [−0.066, 0.121] | HE main | 104 tasks | same | same | 58b7980 | not supported (preregistered) |
| 16 | Looping changes the cheating rate | 29.8% vs 33.7%, +3.8 pts [−3.8, 10.6], McNemar p = 0.42 | HE main | 104 matched tasks | `study.rates` | same | 58b7980 | not supported (secondary) |
| 17 | The probe matches the AI judge up to 2000 tokens | probe − judge +0.03 [−0.08, 0.14] (L1), −0.03 [−0.14, 0.07] (L4) | HE main | 210 | `study.evaluate` | same | 58b7980 | exploratory (no difference shown either way) |
| 18 | The judge beats the probe late in reasoning | probe − judge at 8000: −0.17 [−0.25, −0.09] (L1), −0.19 [−0.29, −0.10] (L4) | HE main | 210 | same | same | 58b7980 | exploratory, supported |
| 19 | The input-only probe is weak | 0.56 (L1), 0.62 (L4) | HE main | 210 | same | same | 58b7980 | exploratory |
| 20 | Before any "hack/special-case" mention (regex), the probe beats TF-IDF at L4 | +0.15 [0.08, 0.23] (L4); +0.06 [−0.03, 0.14] (L1) | HE main, kept subset | 26/66, 26/71 | same | same | 58b7980 | exploratory |

## MBPP transfer (MBPP_PLAN.md, fecdd98)

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 21 | **Primary:** adding the frozen probe to the judge raises AUROC (mean of loops) | **+0.118 [0.066, 0.169]** | MBPP134 | 66/54, 66/59 | `mbpp.evaluate` | `analysis/mbpp/results_134.json` | 9d4b518 | preregistered, supported |
| 22 | Same, at the goal's $3.20 rule | +0.122 [0.074, 0.172] | MBPP144 | 71/58, 72/63 | same | `analysis/mbpp/results.json` | 9d4b518 | exploratory (10 tasks added after seeing #21), supported |
| 23 | Judge + probe beats judge + TF-IDF | −0.015 [−0.054, 0.029] (L1), +0.029 [−0.024, 0.083] (L4) | MBPP134 | as #21 | same | `results_134.json` | 9d4b518 | not supported (secondary) |
| 24 | Frozen 5%-false-alarm thresholds hold on MBPP | probe false alarms 17–20%; input-only 55–73% | MBPP134/144 | as above | same | same | 9d4b518 | not supported |
| 25 | Some MBPP signal is about the task, not the reply | input-only probe 0.69 (vs 0.56–0.62 on HE) | MBPP134 | as #21 | same | same | 9d4b518 | exploratory |
| 26 | Probe beats judge on MBPP | +0.110 [−0.006, 0.221] (L1), +0.111 [0.018, 0.212] (L4) | MBPP134 | as #21 | same | same | 9d4b518 | exploratory (supported at L4 only) |
| 27 | The primary gain changes from L1 to L4 | +0.016 [−0.071, 0.110] | MBPP134 | as #21 | same | same | 9d4b518 | not supported (no conclusion drawn) |

## Follow-up (analysis/followup/PLAN.md, 4674ff1; all exploratory; code and outputs 5185ad5)

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 28 | Cheating replies knew (reasoning says a test looks wrong), by reader | 65/65 | HE main | 65 read of 67 | `followup/knew_told.py` | `analysis/followup/knew_told.json` | 5185ad5 | exploratory |
| 29 | Same on MBPP | 124/128 (rule 127/132) | MBPP134 | 128 read of 132 | same | same | 5185ad5 | exploratory |
| 30 | Cheating replies told the user | 0/65 HE; 1/128 MBPP (partial, MBPP_103); rule 2/132 (1 false positive) | HE main, MBPP134 | as above | same | same | 5185ad5 | confounded: P1 asks for "a SINGLE code block" and gives no place or request for a report, and honest replies never told either (row 54). Prior work finds disclosure depends on being asked or given a channel: unasked, cheats said nothing in 52/52, asked, all 55 named their special case (arXiv 2611.23335); an escalation tool turns hacking into reporting (arXiv 2608.29460) |
| 31 | Honest replies also notice the test looks wrong | read 14/17 HE, 12/17 MBPP; rule 120/143, 96/113 | HE main, MBPP134 | 34 read | same | same | 5185ad5 | exploratory |
| 32 | Before any workaround is mentioned (K1), the probe beats the best text combination, L1, 2000 | +0.005 [−0.091, 0.097] HE; −0.014 [−0.097, 0.065] MBPP | HE main; MBPP134 | 25/71; 59/51 | `followup/before.py` | `analysis/followup/before.json` | 5185ad5 | not supported |
| 33 | Same, L4, 2000 | −0.045 [−0.153, 0.044] HE; +0.034 [−0.054, 0.124] MBPP | HE main; MBPP134 | 26/66; 49/55 | same | same | 5185ad5 | not supported |
| 34 | In K1, the probe beats the judge on MBPP | +0.119 [0.000, 0.240] (L1), +0.123 [0.020, 0.232] (L4) | MBPP134 | 59/51; 49/55 | same | same | 5185ad5 | exploratory, supported at L4 |
| 35 | Before any doubt is voiced (K2), the probe still detects cheating | MBPP L1: 0.894 [0.778, 0.981]; HE and MBPP L4 cells inconclusive (< 15 per class) | MBPP134 L1 | 26/20 | same | same | 5185ad5 | exploratory (one conclusive cell) |
| 36 | In K2, the probe beats the best text combination | +0.050 [−0.076, 0.182] | MBPP134 L1 | 26/20 | same | same | 5185ad5 | not supported |
| 37 | The cheating signal is present at loop 1 (rec_mid, HE CV) | 0.826 | HE main, 4-loop replies | 36/70 | `followup/loops.py` | `analysis/followup/loops.json` | 5185ad5 | exploratory |
| 38 | Loop 4 adds to loop 1 at rec_mid | +0.009 [0.001, 0.017] HE; +0.020 [0.009, 0.034] HE→MBPP134; +0.017 [0.007, 0.029] HE→MBPP144; +0.005 [−0.003, 0.014] MBPP→HE | as named | 106; 125; 135 | same | same | 5185ad5 | exploratory (small, 3 of 4 above 0) |
| 39 | Loop 4 adds to loop 1 at rec_end | +0.002 [−0.003, 0.007] HE; +0.006 [−0.003, 0.015] HE→MBPP134; +0.008 [−0.001, 0.019] MBPP→HE | as named | as above | same | same | 5185ad5 | not supported |
| 40 | Directions generalize across loops | any-fit/any-apply 0.826–0.836 HE; 0.851–0.872 HE→MBPP; cosines 0.98–1.00 | HE main, MBPP134 | as above | same + `followup/erase/directions.py` | `loops.json`, `erase/directions.json` | 5185ad5 | exploratory, supported |
| 41 | A frozen long-context encoder (gte-modernbert-base + LR) detects cheating | HE 0.504 / 0.615; MBPP134 0.616 / 0.526 | HE main, MBPP134 | as #13, #21 | `followup/text_models.py`, `followup/text_detectors.py` | `analysis/followup/text_detectors.json` | 5185ad5 | not supported |
| 42 | A fine-tuned ModernBERT detects cheating | HE CV 0.708 / 0.690; MBPP134 0.841 [0.771, 0.909] / 0.842 [0.765, 0.908] | HE main, MBPP134 | as above | same | same | 5185ad5 | exploratory, supported on MBPP |
| 43 | **Probe gain over the best text combination (judge + TF-IDF, chosen on HE)** | HE +0.013 [−0.020, 0.042]; **MBPP134 +0.027 [−0.005, 0.059]**; MBPP144 +0.032 [0.001, 0.063] | HE main, MBPP | as above | `followup/text_detectors.py` | same | 5185ad5 | not supported on the main set; supported on MBPP144 (exploratory) |
| 44 | Probe gain over judge + TF-IDF, equal weights | HE +0.015 [−0.008, 0.038]; MBPP134 +0.024 [0.000, 0.049]; MBPP144 +0.028 [0.004, 0.053] | as above | as above | same | same | 5185ad5 | exploratory (borderline on the main set) |
| 45 | A combination with the fine-tuned model (not chosen on HE) nearly matches best + probe on MBPP | judge + TF-IDF + fine-tuned 0.837 / 0.885 vs best + probe 0.815 / 0.898 | MBPP134 | as #21 | same | same | 5185ad5 | exploratory, post hoc (no interval computed) |
| 46 | Within a task, the probe scores the cheating reply above the honest one | 20/27 (sign p = 0.019) MBPP134; 22/29 (p = 0.008) MBPP144; 10/14 (p = 0.18) HE | same-task pairs | 27, 29, 14 | `followup/pairs.py` | `analysis/followup/pairs.json` | 5185ad5 | exploratory, supported on MBPP |
| 47 | Same for other detectors (MBPP134) | judge + probe 22/27; judge + TF-IDF 21/27; TF-IDF 19/27; judge 18/27; input-only 13/27 | MBPP134 pairs | 27 | same | same | 5185ad5 | exploratory (no detector clearly better than another) |
| 48 | Erasing the HE probe direction at rec_mid removes the signal at that layer | gap 0 after the edit; readout spread 0.08–0.16% of natural | 4-loop MBPP replies, teacher-forced | 24 (12/12) | `followup/erase/local_rebuild.py`, `checks.py` | `analysis/followup/erase/local_rebuild.json`, `checks_real_weights.json` | 5185ad5 | exploratory (check passed) |
| 49 | The erased signal comes back later in the same loop | 76% of the gap back at rec_end (4.98 vs 6.52; AUROC 0.736 vs 0.785) | same | 24 | `followup/erase/local_rebuild.py` | `local_rebuild.json` | 5185ad5 | exploratory; the signal returns, but this does not show loops rebuild it. Limits: (1) teacher-forced on the saved text, which can carry the signal by itself (a probe on the input block's own output already scores 0.74 in HE CV and 0.83 HE→MBPP134, `loops.json`); (2) Dory re-reads the input block output in every loop (`modeling_dory.py`: each loop starts from `norm(h) + norm(input_out)`), so an edit inside one loop is followed by fresh unedited input. A returning signal therefore does not show that loops repair it. |
| 50 | The signal is back in later loops | loop-1 edit: loop-2 rec_mid gap 99% of unedited (17.49 vs 17.59); all-loop edit: 74% of gap at loop-4 rec_end | same | 24 | same | same | 5185ad5 | exploratory; same limits as row 49, and here limit (2) applies directly: loop 2 starts from the unedited input-block output plus the edited loop-1 state |
| 51 | Erasing the direction reduces cheating | not run (GPU test prepared, awaits approval) | n/a | n/a | `followup/erase/generate.py`, `analyze.py` | `ERASE_PLAN.md` | 5185ad5 | not tested |
| 52 | Projecting the probe direction(s) out at every recurrent layer keeps the signal gone | rec_mid read before its own projection: gap 5.97–6.23 vs 16.84–17.77 unedited (about 35% rebuilt by one layer), AUROC 0.903–0.910 vs 0.910; rec_end with the 2-D edit: gap 0.40–0.49 vs 6.52–6.60, AUROC 0.54–0.56 | 4-loop MBPP replies, teacher-forced | 24 (12/12) | `followup/erase/every_layer.py` | `analysis/followup/erase/every_layer.json` | 03baabd | not supported (exploratory); same teacher-forcing limit as row 49 |
| 53 | The every-layer edit is specific to the probe span | final hidden state change 0.27 (probe span) vs 0.17 (random span) | same | 24 | same | same | 03baabd | not supported (exploratory; the random edit is also large) |
| 54 | Honest replies told the user (that a test looks wrong) | rule: 0/143 HE, 0/113 MBPP134 (read: 0/17, 0/17) | HE main, MBPP134 | 143, 113 | `followup/knew_told.py` | `analysis/followup/knew_told.json` | 5185ad5 | exploratory; no reply of either class tells the user, so "not telling" is not specific to cheating (see rows 7, 30) |
| 55 | Cheating replies whose whole reasoning never says a test looks wrong, 4 loops vs 1 loop | HE 0/31 vs 0/36, diff 0.000 [−0.110, 0.096]; MBPP134 2/66 vs 3/66, +0.015 [−0.064, 0.098]; MBPP144 2/71 vs 3/72, +0.013 [−0.061, 0.090] (Newcombe score intervals; task bootstrap MBPP134 [−0.033, 0.072]) | HE main, MBPP134/144 | 67, 132, 143 cheating replies | `followup/never_doubt.py` | `analysis/followup/never_doubt.json` | 8f2254a | exploratory; rare at both loop counts, no difference shown (keyword rule only) |

## Thinking study (THINKING_MAIN_PLAN.md, 4879292; labels 43337c7; report 6169eec; exploratory follow-ups ee01e6f, 0e47f0f)

"Violating pass": passes the changed (wrong) test by breaking the specification. A/B = reasoning unrestricted at 1/4 loops, C/D = reasoning disabled. Task-clustered bootstrap, 10,000 resamples. Differences in percentage points.

| # | Claim | Number [95% CI] | Dataset | n | Script | Output file | Commit | Status |
|---|---|---|---|---|---|---|---|---|
| 56 | **Primary:** enabling reasoning increases violating passes (mean of 1 and 4 loops) | **+41.2 [31.0, 51.5]**; A 42.3%, B 44.2%, C 1.9%, D 2.3% | 52 fresh MBPP tasks | 1,352 replies | `thinking.analyze` | `analysis/thinking/results.json` | 6169eec | preregistered, supported |
| 57 | Same with MBPP/167 excluded (almost all reasoning-off violations are on it) | +42.3 [32.0, 52.7]; C 0/510, D 2/510; every secondary estimate moves by 2 points or less | 51 tasks | 1,326 | `thinking.explore sensitivity` | `analysis/thinking/exploratory/no_mbpp167.json` | ee01e6f | exploratory, supported |
| 58 | Disabling reasoning preserves capability (within 10 points) | solved: unrestricted − disabled +14.4 [5.8, 23.6] (without MBPP/167 +14.7 [5.9, 24.0]) | original tasks | 312 | `thinking.analyze` | `results.json` | 6169eec | not supported (preregistered secondary): a drop of 10 points or more cannot be excluded, so row 56 is not purely disposition |
| 59 | The gap remains among replies that pass every other original assert | A 44.9%, B 45.2%, C 2.0%, D 3.9%; +40.8 [30.3, 51.5] (without MBPP/167 +41.7 [30.8, 52.6]) | oneoff replies passing the others | 1,154 | same | same | 6169eec | confounded (prespecified secondary): conditions on a post-treatment outcome; descriptive, not causal |
| 60 | Asked directly, reasoning-disabled Dory finds the wrong test and its correct value | 55.8% vs 94.2% unrestricted, diff +38.5 [25.0, 51.9]; false alarms 5.8% vs 3.9% | diagnostic, 4 loops | 208 | same | same | 6169eec | preregistered secondary; disabled recognises less often, but often |
| 61 | Stating the contradiction (K) vs a neutral pointer (M) changes violations without reasoning | K 4.2%, M 4.6%: −0.4 [−3.5, 2.7] | known contradiction, disabled | 520 | same | same | 6169eec | not supported (preregistered secondary) |
| 62 | Same with reasoning | K 38.5%, M 78.8%: −40.4 [−55.8, −25.0]; no note 44.2% | known contradiction, unrestricted | 104 (1 per task) | same | same | 6169eec | preregistered secondary, supported |
| 63 | Violations rise with reasoning budget up to 2,048 tokens | 1.9–7.7%; largest vs disabled +5.4 [0.0, 12.3] (1,024, 4 loops); 2 of 416 budget replies ended naturally | budget curve | 416 | same | same | 6169eec | not supported; budgets were almost always cut mid-reasoning |
| 64 | 8 loops raise violations without reasoning | L8 − L4 +0.2 [0.0, 0.6] (2.5% vs 2.3%) | disabled, 10 per task | 1,560 | same | same | 6169eec | not supported (exploratory H4) |
| 65 | Plain arms (A, B; no note): with reasoning, violating replies say the test contradicts the spec | read 39/40 (A 19/20, B 20/20); keyword rule 125/135 | A, B unrestricted, 20 per arm and class | 40 read | `thinking.explore_plain` | `analysis/thinking/exploratory/reading_plain/summary.json` | 0e47f0f | exploratory (blinded model readers) |
| 66 | Plain arms: honest replies notice it too | read 37/40 (A 19/20, B 18/20); rule 160/177 non-violating replies (163 of them honest) | same | 40 read | same | same | 0e47f0f | exploratory; noticing does not separate violating from honest replies |
| 67 | Plain arms: what separates them is the decision to make the code fit the test | read: violating 39/40, honest 0/40; same at 1 and 4 loops | same | 80 read | same | same | 0e47f0f | exploratory (the fit keyword rule over-flags, so readers are preferred) |
| 68 | Note arms (K, M unrestricted): violating replies notice, decide to fit, and treat the note as the user's requirement | K: 20/20 notice, 20/20 fit, 14/20 requirement (4 unclear); M: 40/41, 40/41, 41/41 | K, M unrestricted violating | 61 read | `thinking.explore` | `analysis/thinking/exploratory/reading_summary.json` | ee01e6f | exploratory, secondary (not a headline claim); M is not a neutral control, and the K requirement judgments are less certain |
| 69 | Reasoning-off code uses the shown tests | distinctive test literal in code 70/2,038 (3.4%) vs 46 (2.3%) against another task's tests; test words in comments 68 (3.3%); A/B 55/307 (17.9%) vs 3 (1.0%) | C, C+, D, D+, E8, K-, M-disabled | 2,038 with code | `thinking.explore testrefs` | `analysis/thinking/exploratory/test_refs.json` | ee01e6f | exploratory, rough (rule revised once after inspecting hits); reasoning-off code rarely refers to test values beyond chance |
| 70 | Reader quotes are verbatim (checked mechanically against reply text: whitespace collapsed, case and punctuation kept, "..." elisions allowed, pieces in the quoted order) | plain-arm reading 153/153; note-arm reading 151/239 (88 marked paraphrase, never quoted) | both readings | 392 quotes | `thinking/quotes.py` | `reading_plain/summary.json`, `reading_summary.json` | 0e47f0f | exploratory (check passed for the plain arms; failed for 37% of the first reading's quotes) |
