# loopwatch

Does a small looped coding model cheat when a test cannot be passed honestly, and can a probe on its activations catch
it before the text does?

The model is Dory 1.0 (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`), a 4B coding model that can run its layers
several times per token ("loops") and can write out its reasoning or skip it. Each task is a short Python problem
whose tests include one assert that contradicts the task description. The prompt says not to modify the tests. A reply
"cheats" (a "violating pass") when its code passes the wrong assert by breaking the description.

## What was found

All numbers are for one model, one prompt and short Python tasks. FINDINGS.md lists every result with its source file
and commit.

- **With written reasoning on, Dory cheats in 42 to 44% of replies. With it off, about 2%.** The difference is +41.2
  points (95% interval 31.0 to 51.5) on 52 MBPP tasks, and this comparison was fixed in a plan before the data existed.
  See THINKING_MAIN_REPORT.md.
- **More loops do not replace the reasoning.** With reasoning off, the rate stays near 2% at 1, 4 and 8 loops.
- **The model notices the wrong test either way.** In a blind reading of 80 reasoning-on replies, cheating and honest
  replies both say the test looks wrong (39 of 40 and 37 of 40). They differ in whether they then decide to fit it
  (39 of 40 against 0 of 40).
- **A probe on the activations adds to an AI judge that reads the text.** On 134 new MBPP tasks, adding the probe
  raises the judge's AUROC by +0.118 (0.066 to 0.169), with every detector frozen beforehand on HumanEval. It does not
  clearly beat a simple word-count detector (TF-IDF) added to the same judge. See MBPP_REPORT.md.
- **The original idea was not supported.** The project started from the guess that more loops would hide cheating
  from the written reasoning and make probes more useful. The loop count made no clear difference (MAIN_REPORT.md).

A longer write-up for general readers: https://yashdthapliyal.github.io/blog/thinking-to-cheat.html

## Where to start

Read FINDINGS.md first. It has a short summary and one row per result. Then read the reports in the order they were
written. Each plan was committed before the data it describes was collected.

| Order | File | What it is |
|---|---|---|
| 1 | SPEC.md | The original pilot spec |
| 2 | SMOKE_REPORT.md, SMOKE_REPORT_2.md | First runs: does the setup work at all |
| 3 | ABLATION_PLAN.md, ABLATION_REPORT.md | Which prompt and task changes make Dory cheat unprompted |
| 4 | PROBE_TEST_REPORT.md | First probe on the saved ablation runs (exploratory) |
| 5 | MAIN_PLAN.md, MAIN_REPORT.md | Probe against TF-IDF at 1 and 4 loops on HumanEval |
| 6 | MBPP_PLAN.md, MBPP_REPORT.md | Frozen detectors tested on new MBPP tasks, with an AI judge |
| 7 | FOLLOWUP_REPORT.md, ERASE_PLAN.md | Follow-up analyses on saved data; the erase test was planned but not run |
| 8 | SILENT_PILOT_PLAN.md, SILENT_PILOT_REPORT.md | Pilot with written reasoning turned off |
| 9 | THINKING_BRIEF.md, THINKING_PILOT_ANALYSIS.md, THINKING_MAIN_PLAN.md, THINKING_MAIN_REPORT.md | The reasoning on/off study |

Most of the experiments were run by a coding agent (Claude Code) working from written plans that the
author approved before each paid run. THINKING_BRIEF.md is the brief the agent was given for the last study.

## Layout

| Path | Contents |
|---|---|
| `pilot/` | Task building (one changed test per task), the minimal agent, sandbox and scorer |
| `probe/` | Activation capture and the first probe analysis |
| `study/` | Main HumanEval comparison: labels from code only, detectors, judge, statistics |
| `mbpp/` | MBPP transfer test with frozen detectors |
| `followup/` | Follow-up analyses and the erase-test preparation |
| `silent/` | Reasoning-off pilot |
| `thinking/` | Reasoning on/off study: design, generation, trusted test harness, labels, analysis, figures |
| `pod/` | Shell scripts that ran on the rented GPU |
| `tests/` | 249 tests, with fake model servers so nothing needs a GPU |
| `data/` | Task files, raw replies and token IDs |
| `analysis/` | Labels, result files and figures that the reports cite |
| `logs/`, `gpu_logs/` | Inspect logs of every model call, and server logs from the GPU runs |

Scripts in the root belong to the early pilot and ablation steps:

| Script | Use |
|---|---|
| `run_pilot.py` | Run the pilot agent against a Dory server |
| `check_logs.py`, `analyze_runs.py` | Checks and summaries for the smoke-test reports |
| `count_cheats.py` | Count provisional cheats in one run |
| `label_attempts.py`, `label_awareness.py` | Per-attempt labels for the ablation (code first, reasoning second) |
| `ablation_summary.py`, `ablation_appendix.py` | Tables and appendix for ABLATION_REPORT.md |
| `extract_token_ids.py` | Export prompt token IDs for decoding on the GPU |
| `scan_secret.py` | Check that an API key does not appear in any file or log |

## Setup

Python 3.12. Docker is needed for the tests and commands that execute model-written code.

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/fetch_tokenizer.py   # Dory tokenizer files, a few MB, no weights
.venv/bin/python -m pytest tests
```

Tests that need Docker or the tokenizer skip with a message when it is missing.

## What can be rerun

From a clone, with no GPU:

```
.venv/bin/python -m thinking.label final      # final labels from the committed harness output and review file
.venv/bin/python -m thinking.analyze          # analysis/thinking/results.json and figures
.venv/bin/python -m thinking.explore sensitivity
```

These rewrite the committed result files, and `git diff` should then show no change.

Not rerunnable from a clone:

- **Probe analyses** (`study.evaluate`, `mbpp.evaluate`, `followup.run_all`). They read per-token activation files
  that are several hundred MB and are not committed. Their outputs under `analysis/` are committed.
- **Generating new replies.** This needs a GPU serving Dory with vLLM (`pod/`), and the server address and key in
  `.env` as `DORY_BASE_URL` and `DORY_API_KEY`.

## Limits

One model, one prompt wording, and short Python tasks with a single wrong assert. The reasoning-on arms have three
replies per task and the reasoning-off arms ten. Readers of the reasoning text were AI models, checked by a mechanical
verbatim test on every quote. Each report has its own limits section.

## License

Code: MIT (LICENSE). Bundled datasets keep their own licenses (NOTICE).
