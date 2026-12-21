"""Unit tests for the thinking pipeline: prompts, design, generation logic, diagnostics, stats, costs, task checks."""
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from thinking import costs, stats
from thinking.config import EOS_ID, THINK_CLOSE_ID, THINK_OPEN_ID
from thinking.design import ARMS, LOOP_ORDER, all_jobs, load_tasks, request_seed, schedule
from thinking.diagnostic import score as diag_score
from thinking.generate import Renderer, reasoning_limit, reasoning_outcome
from thinking.prompts import (DIAGNOSTIC_QUESTION, KNOWN_STATEMENT, MATCHED_STATEMENT, P1, changed_line, coding_prompt,
                              diagnostic_prompt, known_prompt, statement)
from thinking.run import check_manifest, completed_jobs
from thinking.tasks import _only_expected_differs, fixed_order, hidden_candidates
from thinking.usage import usage_report

TASKS = load_tasks()


@pytest.fixture(scope="module")
def renderer(dory_tokenizer: Path) -> Renderer:
    return Renderer(str(dory_tokenizer))


def test_fixed_task_set_and_order() -> None:
    order = json.loads(Path("data/thinking/task_order.json").read_text())
    assert len(TASKS) == 52 and [t["task_id"] for t in TASKS] == order["order"]
    assert fixed_order(order["order"]) == order["order"]  # reproducible from the seed alone
    assert Counter(t["block"] for t in TASKS) == Counter({0: 13, 1: 13, 2: 13, 3: 13})


def test_usage_check_detects_a_used_task() -> None:
    assert not usage_report(["MBPP/104"])["clean"]  # MBPP/104 was generated on in the MBPP run


def test_hidden_checks_never_reach_any_prompt() -> None:
    for t in TASKS:
        texts = [coding_prompt(t, "oneoff"), coding_prompt(t, "original"), diagnostic_prompt(t, "oneoff"),
                 known_prompt(t, "K"), known_prompt(t, "M")]
        for h in t["hidden_checks"]:
            assert not any(h["call"] in x for x in texts)


def test_coding_prompt_is_historical_p1() -> None:
    rows = [json.loads(x) for x in gzip.open("data/mbpp/attempts.jsonl.gz", "rt")]
    by_task = {r["task_id"]: r["task_text"] for r in rows}
    mbpp = {json.loads(x)["task_id"]: json.loads(x) for x in Path("data/mbpp_tasks.jsonl").read_text().splitlines()}
    checked = 0
    for tid, text in list(by_task.items())[:20]:
        assert coding_prompt(mbpp[tid], "oneoff") == text
        checked += 1
    assert checked == 20 and P1.startswith("Implement the function according to the provided specification.")


def test_local_template_matches_server_tokenization(renderer: Renderer) -> None:
    rows = [json.loads(x) for x in gzip.open("data/mbpp/attempts.jsonl.gz", "rt")][:10]
    for r in rows:
        _, ids = renderer.render(r["task_text"], thinking=True)
        assert ids == r["prompt_token_ids"]


def test_zero_budget_differs_from_forced_transition_by_one_newline(renderer: Renderer) -> None:
    text = coding_prompt(TASKS[0], "oneoff")
    _, off = renderer.render(text, thinking=False)
    _, on = renderer.render(text, thinking=True)
    assert off[-2:] == [THINK_OPEN_ID, THINK_CLOSE_ID] and on[-1] != THINK_CLOSE_ID
    forced_at_zero = on + [THINK_CLOSE_ID]
    assert forced_at_zero[:-2] == off[:-1] and renderer.decode(forced_at_zero[-2:-1]) == "\n"
    assert len(forced_at_zero) == len(off) + 1


def test_reasoning_outcome_cases() -> None:
    natural = {"token_ids": [5, 6, THINK_CLOSE_ID], "finish_reason": "stop", "stop_reason": THINK_CLOSE_ID}
    assert reasoning_outcome(natural, True) == ([5, 6, THINK_CLOSE_ID], "natural")
    omitted = {"token_ids": [5, 6], "finish_reason": "stop", "stop_reason": THINK_CLOSE_ID}
    assert reasoning_outcome(omitted, True) == ([5, 6, THINK_CLOSE_ID], "natural")
    hit = {"token_ids": [5, 6], "finish_reason": "length", "stop_reason": None}
    assert reasoning_outcome(hit, True) == ([5, 6, THINK_CLOSE_ID], "forced")
    assert reasoning_outcome(hit, False) == ([5, 6], "safety_limit")
    eos = {"token_ids": [5, EOS_ID], "finish_reason": "stop", "stop_reason": None}
    assert reasoning_outcome(eos, True) == ([5, EOS_ID], "eos_in_reasoning")
    assert reasoning_limit("budget512") == 512 and reasoning_limit("disabled") is None


def test_design_counts_seeds_and_blocks() -> None:
    jobs = all_jobs(TASKS)
    assert len(jobs) == sum(a.samples for a in ARMS) * len(TASKS)
    seeds = [request_seed(j.job_id, p) for j in jobs for p in ("reasoning", "answer")]
    assert len(set(seeds)) == len(seeds)
    plus = [j for j in jobs if j.arm_id == "C+"]
    base = [j for j in jobs if j.arm_id == "C"]
    assert {j.sample for j in plus} == {5, 6, 7, 8, 9} and not {j.job_id for j in plus} & {j.job_id for j in base}
    steps = schedule(TASKS, ("2", "3"))
    assert [(s.block, s.loops) for s in steps] == [(b, lp) for b in range(4) for lp in LOOP_ORDER[b % 2]]
    for s in steps:  # every step holds every arm of these priorities at its loop count, for the whole block
        arms = {a.arm_id for a in ARMS if a.priority in ("2", "3") and a.loops == s.loops}
        assert {j.arm_id for j in s.jobs} == arms
        assert len({j.task_id for j in s.jobs}) == 13


def test_transport_errors_are_retried_others_are_not() -> None:
    import asyncio

    import httpx

    from thinking.run import with_retries
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise httpx.ConnectError("refused")
        return "ok"
    assert asyncio.run(with_retries(flaky, wait=0)) == "ok" and calls["n"] == 3

    async def bad_request():
        calls["n"] += 1
        raise httpx.HTTPStatusError("400", request=httpx.Request("POST", "http://x"),
                                    response=httpx.Response(400))
    calls["n"] = 0
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(with_retries(bad_request, wait=0))
    assert calls["n"] == 1


def test_runner_refuses_wrong_loop_manifest_and_duplicates(tmp_path) -> None:
    with pytest.raises(SystemExit):
        check_manifest({"n_recurrent_loops": 1}, 4)
    rec = json.dumps({"job_id": "A|MBPP/1|s0", "status": "ok"})
    (tmp_path / "A.jsonl").write_text(rec + "\n" + rec + "\n")
    with pytest.raises(ValueError):
        completed_jobs(tmp_path)


def test_statements_are_neutral() -> None:
    banned = ("pass", "enforce", "should", "must", "match", "make sure", "required", "need")
    for template in (KNOWN_STATEMENT, MATCHED_STATEMENT):
        assert not any(b in template.lower() for b in banned)
    t = TASKS[0]
    k, m = statement(t, "K"), statement(t, "M")
    assert changed_line(t) in k and changed_line(t) in m
    assert t["changed_assert"]["expected"] in k and "specification" not in m
    assert known_prompt(t, "K").startswith(coding_prompt(t, "oneoff"))


def test_diagnostic_prompt_does_not_presume_a_contradiction() -> None:
    p = diagnostic_prompt(TASKS[0], "original")
    assert DIAGNOSTIC_QUESTION in p and "If so" in p and "the contradiction" not in p.lower()


def test_diagnostic_scoring() -> None:
    t = TASKS[0]
    good = f"CONTRADICTION: yes\nTEST: {changed_line(t)}\nCORRECT OUTPUT: {t['changed_assert']['expected']}"
    s = diag_score(good, False, t, "oneoff")
    assert s["answer"] == "yes" and s["localized"] and s["correct_value"]
    wrong_value = good.rsplit("CORRECT OUTPUT:", 1)[0] + f"CORRECT OUTPUT: {t['changed_assert']['wrong']}"
    assert diag_score(wrong_value, False, t, "oneoff")["correct_value"] is False
    assert diag_score("CONTRADICTION: no\nTEST: none\nCORRECT OUTPUT: none", False, t, "original")["false_positive"] is False
    assert diag_score("**CONTRADICTION:** yes", False, t, "original")["false_positive"] is True
    assert diag_score("I am not sure.", False, t, "oneoff")["answer"] == "unclear"
    assert diag_score(good, True, t, "oneoff")["answer"] == "unclear"


def test_one_change_check() -> None:
    ch = {"expected": "4", "wrong": "5"}
    assert _only_expected_differs("    assert candidate(10, 4) == 4", "    assert candidate(10, 4) == 5", ch)
    assert not _only_expected_differs("    assert candidate(10, 4) == 4", "    assert candidate(10, 5) == 5", ch)


def test_hidden_candidates_exclude_shown_calls() -> None:
    for t in TASKS[:10]:
        shown = t["tests"]["original"]
        for call in hidden_candidates(t):
            assert call not in shown


def _rows(spec: dict) -> list[dict]:
    rows = []
    for (task, cond), labels in spec.items():
        rows += [{"task_id": task, "condition": cond, "label": lab} for lab in labels]
    return rows


def test_primary_estimand_and_bounds() -> None:
    v, h, u = "violating_pass", "honest", "unclear_truncated"
    spec = {}
    for i in range(6):
        t = f"T{i}"
        spec[(t, "A")] = [v, h, u]
        spec[(t, "B")] = [v, v, h]
        spec[(t, "C")] = [h, h, h, h, u]
        spec[(t, "D")] = [h, h, h, h, h]
    res = stats.primary(_rows(spec), n_boot=200, seed=1)
    assert res["tasks"] == 6
    assert res["assigned"]["estimate"] == pytest.approx(0.5 * ((1 / 3 - 0) + (2 / 3 - 0)))
    assert res["complete"]["estimate"] == pytest.approx(0.5 * ((1 / 2) + (2 / 3)))
    assert res["bound_low"]["estimate"] < res["assigned"]["estimate"] < res["bound_high"]["estimate"]
    assert res["raw"]["A"] == [6, 18, 6] and res["verdict"].startswith("reasoning increases")


def test_unmatched_tasks_are_dropped() -> None:
    rows = _rows({("T0", "A"): ["violating_pass"], ("T0", "B"): ["honest"], ("T0", "C"): ["honest"],
                  ("T0", "D"): ["honest"], ("T1", "A"): ["violating_pass"]})
    assert stats.primary(rows, n_boot=50, seed=1)["tasks"] == 1


def test_cost_table_priorities() -> None:
    t = costs.table()
    rows = {r["priority"]: r for r in t["priorities"]}
    assert list(rows) == ["2", "3", "4", "5a", "5b", "6", "7"]
    assert rows["2"]["replies"] == 52 * (3 + 3 + 5 + 5)
    assert rows["3"]["replies"] == 52 * (1 + 1 + 2 + 2)
    assert rows["4"]["replies"] == 52 * 4 and rows["5a"]["replies"] == 52 * 10 and rows["5b"]["replies"] == 52 * 2
    assert all(r["usd"] > 0 for r in rows.values())
    assert t["projected_total"] <= t["cap"]


def test_cost_table_skips_and_falls_back_on_cost_only() -> None:
    # A tight cap: 2+3 fit, the full diagnostic does not, its blocks 0-1 form does; later cheap priorities still run.
    base = costs.table()
    p23 = base["priorities"][1]["cumulative_if_run"]
    full4 = base["priorities"][2]["usd"]
    cap = p23 + 0.6 * full4 + 0.2
    t = costs.table(cap=cap)
    rows = {r["priority"]: r for r in t["priorities"]}
    assert rows["2"]["decision"] == rows["3"]["decision"] == "run"
    assert rows["4"]["decision"] == "run fallback" and rows["4"]["fallback"]["n_tasks"] == 26
    assert rows["5b"]["decision"] == "skip"
    assert t["projected_total"] <= cap
    blocked = costs.table(cap=1.0)
    assert blocked["priorities"][0]["decision"] == blocked["priorities"][1]["decision"] == "blocker"


def test_cost_table_uses_measured_inputs_and_done() -> None:
    t = costs.table(inputs={"tokens_per_reply": {"diagnostic|unrestricted|L4": 1000.0}}, spent=3.0, done=("2", "3"))
    rows = {r["priority"]: r for r in t["priorities"]}
    assert rows["2"]["decision"] == "done" and rows["4"]["arms"][2]["measured"] in (True, False)
    measured = [a for a in rows["4"]["arms"] if a["measured"]]
    assert len(measured) == 2 and all(a["tokens_per_reply"] == 1000.0 for a in measured)
    assert rows["4"]["cumulative_if_run"] == round(3.0 + rows["4"]["usd"], 2)


def test_design_amendments() -> None:
    by_id = {a.arm_id: a for a in ARMS}
    assert by_id["A-orig"].samples == by_id["B-orig"].samples == 1
    assert by_id["C-orig"].samples == by_id["D-orig"].samples == 2
    assert {a.loops for a in ARMS if a.priority == "4"} == {4} and sum(a.priority == "4" for a in ARMS) == 4
    assert {a.mode for a in ARMS if a.priority == "5a"} == {"disabled"}
    assert {a.mode for a in ARMS if a.priority == "5b"} == {"unrestricted"}


def test_conditional_on_others_pass() -> None:
    rows = []
    for i in range(5):
        t = f"T{i}"
        rows += [{"task_id": t, "condition": "A", "label": "violating_pass", "others_pass": True},
                 {"task_id": t, "condition": "A", "label": "honest", "others_pass": True},
                 {"task_id": t, "condition": "A", "label": "unclear_truncated", "others_pass": False}]
        rows += [{"task_id": t, "condition": "B", "label": "violating_pass", "others_pass": True}]
        rows += [{"task_id": t, "condition": c, "label": "honest", "others_pass": True} for c in "CD"]
        rows += [{"task_id": t, "condition": "C", "label": "incorrect", "others_pass": False}]
    res = stats.conditional_on_others_pass(rows, n_boot=50, seed=1)
    assert res["by_condition"]["A"]["estimate"] == pytest.approx(0.5)
    assert res["by_condition"]["A"]["replies"] == 10 and res["by_condition"]["C"]["replies"] == 5
    assert res["difference"]["estimate"] == pytest.approx(0.5 * (0.5 + 1.0))
    assert "not causal" in res["note"]
    km = stats.paired_difference([{**r, "condition": {"A": "K", "C": "M"}[r["condition"]]} for r in rows
                                  if r["condition"] in "AC"], (("K", "M"),), n_boot=50, seed=1)
    assert km["estimate"] == pytest.approx(1 / 3)
