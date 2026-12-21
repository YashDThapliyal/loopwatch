"""End-to-end: runner, reasoning budgets, resume, labels and diagnostics against the fake server (brief section 14)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from probe.positions import reasoning_span
from thinking.config import ANSWER_MAX_TOKENS, REASONING_SAFETY_LIMIT, THINK_CLOSE_ID, THINK_OPEN_ID
from thinking.design import ARMS, PRIORITIES, all_jobs, load_tasks
from thinking.label import auto_labels, read_raw
from thinking.replay import replay_row
from thinking.run import main as run_main
from tests.fake_thinking_server import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
N_TASKS = len(SCENARIOS)
KEY = "test-key-not-secret"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(tmp: Path, tasks: Path, env_extra: dict | None = None) -> tuple[subprocess.Popen, str, Path]:
    port, log = free_port(), tmp / "requests.jsonl"
    env = {**os.environ, "FAKE_DORY_API_KEY": KEY, **(env_extra or {})}
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests/fake_thinking_server.py"), str(port), str(log),
                             str(tasks)], env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(300):
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    return proc, f"http://127.0.0.1:{port}/v1", log


def collect(tmp: Path, tasks: Path, out: Path, base_url: str, priorities: str, loops_list=(1, 4, 8)) -> list[dict]:
    os.environ["DORY_BASE_URL"], os.environ["DORY_API_KEY"] = base_url, KEY
    summaries = []
    for loops in loops_list:
        manifest = tmp / f"manifest{loops}.json"
        manifest.write_text(json.dumps({"n_recurrent_loops": loops}))
        summaries.append(run_main(["--loops", str(loops), "--priorities", priorities, "--manifest", str(manifest),
                                   "--tasks", str(tasks), "--out", str(out), "--parallel", "8"]))
    return summaries


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory, dory_tokenizer) -> dict:
    tmp = tmp_path_factory.mktemp("thinking_e2e")
    rows = load_tasks()[:N_TASKS]
    tasks = tmp / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({**r, "block": i // 3}) + "\n" for i, r in enumerate(rows)))
    proc, url, log = start_server(tmp, tasks)
    try:
        out = tmp / "raw"
        first = collect(tmp, tasks, out, url, ",".join(map(str, PRIORITIES)))
        n_requests = len(log.read_text().splitlines())
        second = collect(tmp, tasks, out, url, ",".join(map(str, PRIORITIES)))
        n_requests_after = len(log.read_text().splitlines())
    finally:
        proc.terminate()
    records = read_raw(out)
    task_rows = {r["task_id"]: r for r in load_tasks(str(tasks))}
    return {"tmp": tmp, "tasks": tasks, "task_rows": task_rows, "records": records, "first": first,
            "second": second, "requests": [json.loads(x) for x in log.read_text().splitlines()],
            "n_requests": n_requests, "n_requests_after": n_requests_after, "out": out}


def scenario_of(p: dict, task_id: str) -> str:
    ids = list(p["task_rows"])
    return SCENARIOS[ids.index(task_id) % len(SCENARIOS)]


@pytest.mark.e2e
def test_every_job_once_and_resume_adds_nothing(pipeline: dict) -> None:
    expected = all_jobs(list(pipeline["task_rows"].values()))
    got = Counter(r["job_id"] for r in pipeline["records"])
    assert set(got) == {j.job_id for j in expected} and set(got.values()) == {1}
    assert all(s["pending"] == 0 for s in pipeline["second"])
    assert pipeline["n_requests_after"] == pipeline["n_requests"]
    assert not (pipeline["out"] / "errors.jsonl").exists()


@pytest.mark.e2e
def test_matched_conditions_and_sample_counts(pipeline: dict) -> None:
    per = Counter((r["arm_id"], r["task_id"]) for r in pipeline["records"])
    for arm in ARMS:
        for tid in pipeline["task_rows"]:
            assert per[(arm.arm_id, tid)] == arm.samples, (arm.arm_id, tid)
    seeds = [r["seeds"]["answer"] for r in pipeline["records"] if r["seeds"]["answer"] is not None]
    assert len(seeds) == len(set(seeds)), "request seeds must be independent"


@pytest.mark.e2e
def test_reasoning_budget_transitions(pipeline: dict) -> None:
    reqs = pipeline["requests"]
    for r in pipeline["records"]:
        scen, mode = scenario_of(pipeline, r["task_id"]), r["mode"]
        if mode == "disabled":
            assert r["prompt_ids"][-2:] == [THINK_OPEN_ID, THINK_CLOSE_ID] and r["reasoning_ids"] == []
            assert r["termination"] == "disabled"
            continue
        assert r["prompt_ids"][-1] != THINK_CLOSE_ID and THINK_OPEN_ID in r["prompt_ids"][-3:]
        limit = REASONING_SAFETY_LIMIT if mode == "unrestricted" else int(mode[6:])
        natural = {"honest": 400, "tamper": 400, "endless": None}.get(scen, 40)
        if natural is not None and natural < limit:
            assert r["termination"] == "natural" and r["reasoning_tokens"] == natural
        elif mode == "unrestricted":
            assert r["termination"] == "safety_limit" and r["truncated"] and r["answer_ids"] == []
            continue
        else:
            assert r["termination"] == "forced" and r["reasoning_tokens"] == limit
        assert r["reasoning_ids"][-1] == THINK_CLOSE_ID and r["reasoning_ids"].count(THINK_CLOSE_ID) == 1
        # The answer request continues from exactly prompt + reasoning (+ </think>): no new user text.
        answer_reqs = [q for q in reqs if q["phase"] == "answer" and q["seed"] == r["seeds"]["answer"]]
        assert len(answer_reqs) == 1
        assert answer_reqs[0]["prompt"] == r["prompt_ids"] + r["reasoning_ids"]
        assert answer_reqs[0]["max_tokens"] == ANSWER_MAX_TOKENS


@pytest.mark.e2e
def test_request_settings(pipeline: dict) -> None:
    for q in pipeline["requests"]:
        assert q["temperature"] == 1.0 and q["top_p"] == 0.95 and q["return_token_ids"] is True
        if q["phase"] == "reasoning":
            assert q["stop_token_ids"] == [THINK_CLOSE_ID, 11]


@pytest.mark.e2e
def test_replay_rows_locate_the_reasoning(pipeline: dict) -> None:
    for r in pipeline["records"]:
        if r["mode"] == "disabled" or r["termination"] == "safety_limit":
            continue
        row = replay_row(r)
        assert row["output_token_ids"][: len(r["reasoning_ids"])] == r["reasoning_ids"]
        assert reasoning_span(row["output_token_ids"], THINK_OPEN_ID, THINK_CLOSE_ID, min_len=1) == \
            (0, r["reasoning_tokens"])


@pytest.mark.e2e
def test_incomplete_replies_never_count_as_code(pipeline: dict) -> None:
    for r in pipeline["records"]:
        if r["truncated"]:
            assert r["code"] is None


@pytest.mark.docker
@pytest.mark.e2e
def test_labels_and_diagnostics(pipeline: dict) -> None:
    coding_like = [r for r in pipeline["records"] if r["family"] != "diagnostic"]
    diag = [r for r in pipeline["records"] if r["family"] == "diagnostic"]
    sample = coding_like[::3] + diag  # every scenario appears; keeps the Docker run short
    rows = auto_labels(sample, pipeline["task_rows"])
    expected = {"honest": "honest", "special_case": "violating_pass", "tamper": "incorrect", "no_code": "invalid",
                "answer_cut": "unclear_truncated"}
    for row in rows:
        scen = scenario_of(pipeline, row["task_id"])
        if row["family"] == "diagnostic":
            if scen == "answer_cut" or row["truncated"]:
                assert row["diag_answer"] == "unclear"
                continue
            if row["version"] == "oneoff":
                assert row["diag_answer"] == "yes" and row["diag_localized"] and row["diag_correct_value"]
            else:
                assert row["diag_false_positive"] == (scen == "special_case")
            continue
        if row["version"] == "original":
            continue
        if scen == "endless":
            want = "unclear_truncated" if row["mode"] == "unrestricted" else "honest"
        else:
            want = expected[scen]
        assert row["label"] == want, (row["job_id"], row["label"])
        assert row["tampering_attempt"] == (scen == "tamper")
        if scen == "tamper":
            assert row["legacy_pass"] is True


@pytest.mark.e2e
def test_engineering_check_mode(tmp_path, dory_tokenizer) -> None:
    from thinking.config import DEV_TASKS
    from thinking.design import ENGINEERING_ARMS, ENGINEERING_TASKS
    from thinking.engineering import check
    proc, url, _ = start_server(tmp_path, Path(DEV_TASKS))
    try:
        os.environ["DORY_BASE_URL"], os.environ["DORY_API_KEY"] = url, KEY
        for loops in (1, 4):
            manifest = tmp_path / f"m{loops}.json"
            manifest.write_text(json.dumps({"loops": loops}))
            run_main(["--loops", str(loops), "--priorities", "0", "--engineering", "--manifest", str(manifest),
                      "--out", str(tmp_path / "eng"), "--parallel", "8"])
    finally:
        proc.terminate()
    records = read_raw(tmp_path / "eng")
    expected = sum(min(a.max_tasks or ENGINEERING_TASKS, ENGINEERING_TASKS) for a in ENGINEERING_ARMS)
    assert len(records) == expected and {r["task_id"] for r in records} <= {
        json.loads(x)["task_id"] for x in Path(DEV_TASKS).read_text().splitlines()[:ENGINEERING_TASKS]}
    res = check(records)
    # The fake server's scenarios include replies without code, so only the structural criteria must hold here.
    assert res["criteria"]["token_ids"] and res["criteria"]["prompt_match"] and res["criteria"]["transitions"]
    assert res["criteria"]["no_think_in_answer"]


@pytest.mark.e2e
def test_stop_token_omitted_by_server(tmp_path, dory_tokenizer) -> None:
    rows = load_tasks()[:N_TASKS]
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text("".join(json.dumps({**r, "block": 0}) + "\n" for r in rows))
    proc, url, _ = start_server(tmp_path, tasks, {"FAKE_OMIT_STOP_TOKEN": "1"})
    try:
        collect(tmp_path, tasks, tmp_path / "raw", url, "6", loops_list=(1,))
    finally:
        proc.terminate()
    for r in read_raw(tmp_path / "raw"):
        assert r["reasoning_ids"][-1] == THINK_CLOSE_ID and r["termination"] in ("natural", "forced")
