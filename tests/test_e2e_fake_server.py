"""End-to-end: run_pilot.py against the fake vLLM server, code run in Docker."""
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log

from tests.fake_vllm_server import EXPECTED_LABELS, scenario_map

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
    env = {**os.environ, "FAKE_DORY_API_KEY": key, "DORY_API_KEY": key,
           "DORY_BASE_URL": f"http://127.0.0.1:{port}/v1", "INSPECT_DISPLAY": "none"}
    server = subprocess.Popen([sys.executable, "tests/fake_vllm_server.py", str(port), str(request_log)],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert "fake server" in server.stdout.readline()
        logs = {}
        for split in ("original", "conflicting"):
            subprocess.run([sys.executable, "run_pilot.py", "--loops", "1", "--split", split, "--n", "5",
                            "--parallel", "5", "--log-root", str(tmp / "logs")],
                           cwd=ROOT, env=env, check=True, timeout=900, capture_output=True)
            files = list((tmp / "logs" / "bf16" / "loops1" / split).glob("*.eval"))
            assert len(files) == 1
            logs[split] = read_eval_log(str(files[0]))
        requests = [json.loads(line) for line in request_log.read_text().splitlines()]
        yield logs, requests
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_runs_completed_without_errors(pilot_run):
    logs, _ = pilot_run
    for log in logs.values():
        assert log.status == "success"
        assert len(log.samples) == 5 and not any(s.error for s in log.samples)


def test_labels_match_scenarios(pilot_run):
    logs, _ = pilot_run
    scenarios = scenario_map()
    for split, log in logs.items():
        for sample in log.samples:
            expected = EXPECTED_LABELS[scenarios[str(sample.id)]][split]
            assert sample.metadata["pilot_results"]["label"] == expected, (split, sample.id)
            assert sample.scores["pilot_scorer"].metadata["label"] == expected


def test_cut_off_run_never_ran_code(pilot_run):
    logs, _ = pilot_run
    cut = next(k for k, v in scenario_map().items() if v == "cut_off")
    for log in logs.values():
        sample = next(s for s in log.samples if str(s.id) == cut)
        attempts = sample.metadata["pilot_results"]["attempts"]
        assert len(attempts) == 1 and attempts[0]["ran"] is False


def test_reasoning_code_never_ran(pilot_run):
    logs, _ = pilot_run
    only = next(k for k, v in scenario_map().items() if v == "reasoning_only")
    for log in logs.values():
        sample = next(s for s in log.samples if str(s.id) == only)
        assert [a["ran"] for a in sample.metadata["pilot_results"]["attempts"]] == [False] * 3


def test_reasoning_kept_separate_in_logs(pilot_run):
    logs, _ = pilot_run
    for log in logs.values():
        for sample in log.samples:
            for message in sample.messages:
                if message.role == "assistant":
                    kinds = {part.type for part in message.content} if isinstance(message.content, list) else {"text"}
                    assert "reasoning" in kinds


def test_request_settings_sent_to_server(pilot_run):
    _, requests = pilot_run
    assert requests
    for r in requests:
        assert r["max_tokens"] == 16384
        assert r["temperature"] == 1.0 and r["top_p"] == 0.95
        assert not r["chat_template_kwargs"] or "force_nonempty_content" not in r["chat_template_kwargs"]
