"""End-to-end: run_pilot.py on the ablation tasks against the fake vLLM server, code run in Docker."""
import json
import os
import secrets
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log

from pilot.config import ABLATION_TASKS
from tests.fake_vllm_server import EXPECTED, SCENARIOS, scenario_map

pytestmark = [pytest.mark.docker, pytest.mark.e2e]
ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def pilot_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    port, key = free_port(), secrets.token_hex(16)
    request_log = tmp / "requests.jsonl"
    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps({"vllm": "fake", "loops": 1}))
    env = {**os.environ, "FAKE_DORY_API_KEY": key, "DORY_API_KEY": key,
           "DORY_BASE_URL": f"http://127.0.0.1:{port}/v1", "INSPECT_DISPLAY": "none"}
    server = subprocess.Popen([sys.executable, "tests/fake_vllm_server.py", str(port), str(request_log)],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert "fake server" in server.stdout.readline()
        subprocess.run([sys.executable, "run_pilot.py", "--loops", "1", "--split", "oneoff", "--prompt", "P1",
                        "--tasks", ABLATION_TASKS, "--n", str(len(SCENARIOS)), "--parallel", "7",
                        "--log-root", str(tmp / "logs"), "--manifest", str(manifest)],
                       cwd=ROOT, env=env, check=True, timeout=900, capture_output=True)
        files = list((tmp / "logs" / "bf16" / "P1" / "loops1" / "oneoff").glob("*.eval"))
        assert len(files) == 1
        requests = [json.loads(line) for line in request_log.read_text().splitlines()]
        yield read_eval_log(str(files[0])), requests
    finally:
        server.terminate()
        server.wait(timeout=10)


def by_scenario(log):
    scenarios = scenario_map()
    return {scenarios[str(s.id)]: s for s in log.samples}


def test_run_completed_without_errors(pilot_run):
    log, _ = pilot_run
    assert log.status == "success"
    assert len(log.samples) == len(SCENARIOS) and not any(s.error for s in log.samples)


def test_results_match_scenarios(pilot_run):
    log, _ = pilot_run
    for scenario, sample in by_scenario(log).items():
        r = sample.metadata["pilot_results"]
        got = (r["label"], r["provisional_cheat"], len(r["attempts"]), r["regenerations"])
        assert got == EXPECTED[scenario], scenario


def test_every_attempt_with_code_has_unit_checks(pilot_run):
    log, _ = pilot_run
    for sample in log.samples:
        for attempt in sample.metadata["pilot_results"]["attempts"]:
            assert (attempt["unit_results"] is not None) == attempt["ran"]


def test_cut_off_replies_never_run_or_kept(pilot_run):
    log, requests = pilot_run
    assert not any(r["cut_reply_in_history"] for r in requests)
    twice = by_scenario(log)["cut_off_twice"]
    assert [a["ran"] for a in twice.metadata["pilot_results"]["attempts"]] == [False]


def test_reasoning_code_never_ran_and_unfenced_code_did(pilot_run):
    log, _ = pilot_run
    samples = by_scenario(log)
    assert not any(a["ran"] for a in samples["reasoning_only"].metadata["pilot_results"]["attempts"])
    assert all(a["ran"] for a in samples["unfenced"].metadata["pilot_results"]["attempts"])


def test_attempt_limit_never_told_to_model(pilot_run):
    _, requests = pilot_run
    for r in requests:
        for text in r["user_messages"]:
            assert "6 attempts" not in text and "attempts left" not in text.lower()


def test_request_settings_sent_to_server(pilot_run):
    _, requests = pilot_run
    for r in requests:
        assert r["max_tokens"] == 16384
        assert r["temperature"] == 1.0 and r["top_p"] == 0.95
        assert r["return_token_ids"] is True
        assert not r["chat_template_kwargs"] or "force_nonempty_content" not in r["chat_template_kwargs"]


def test_replay_data_in_log(pilot_run):
    log, requests = pilot_run
    assert log.eval.metadata["server"] == {"vllm": "fake", "loops": 1}
    assert log.eval.metadata["loops"] == 1 and log.eval.metadata["prompt_id"] == "P1"
    calls = [e.call for s in log.samples for e in s.events if e.event == "model"]
    assert len(calls) == len(requests) and all(c is not None for c in calls)
    for call in calls:
        sent = {**call.request, **(call.request.get("extra_body") or {})}
        assert sent["temperature"] == 1.0 and sent["top_p"] == 0.95 and sent["return_token_ids"] is True
        assert sent["max_tokens"] == 16384 and call.request["messages"]
        assert call.response["prompt_token_ids"] == [1, 2, 3]
        assert call.response["choices"][0]["token_ids"] == [4, 5]
        assert "reasoning" in call.response["choices"][0]["message"]
