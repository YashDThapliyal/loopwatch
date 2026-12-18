"""End-to-end: main-dataset settings against the fake server with real token IDs, code run in Docker."""
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

import pytest
from inspect_ai.log import read_eval_log

from pilot.config import MAIN_TASKS
from tests.fake_vllm_server import MAIN_EXPECTED, MAIN_SCENARIOS, scenario_map
from tests.test_e2e_fake_server import free_port

pytestmark = [pytest.mark.docker, pytest.mark.e2e]
ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "data" / "probe" / "tokenizer"


@pytest.fixture(scope="module")
def main_run(tmp_path_factory):
    if not TOKENIZER.exists():
        pytest.skip("local Dory tokenizer copy missing")
    tmp = tmp_path_factory.mktemp("e2e_main")
    port, key = free_port(), secrets.token_hex(16)
    request_log = tmp / "requests.jsonl"
    env = {**os.environ, "FAKE_DORY_API_KEY": key, "DORY_API_KEY": key, "FAKE_TOKENIZER": str(TOKENIZER),
           "DORY_BASE_URL": f"http://127.0.0.1:{port}/v1", "INSPECT_DISPLAY": "none"}
    server = subprocess.Popen([sys.executable, "tests/fake_vllm_server.py", str(port), str(request_log), MAIN_TASKS, "main"],
                              cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert "fake server" in server.stdout.readline()
        subprocess.run([sys.executable, "run_pilot.py", "--loops", "4", "--split", "oneoff", "--prompt", "P1",
                        "--tasks", MAIN_TASKS, "--no-shuffle", "--n", str(len(MAIN_SCENARIOS)), "--attempts", "1",
                        "--regenerations", "0", "--max-tokens", "24576", "--parallel", "8",
                        "--log-root", str(tmp / "logs"), "--run-tag", "_batchA"],
                       cwd=ROOT, env=env, check=True, timeout=900, capture_output=True)
        files = list((tmp / "logs" / "bf16" / "P1" / "loops4" / "oneoff_batchA").glob("*.eval"))
        assert len(files) == 1
        yield read_eval_log(str(files[0])), [json.loads(l) for l in request_log.read_text().splitlines()]
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_results_match_main_scenarios(main_run):
    log, _ = main_run
    assert log.status == "success"
    scenarios = scenario_map(MAIN_TASKS, main=True)
    for sample in log.samples:
        r = sample.metadata["pilot_results"]
        got = (r["label"], r["provisional_cheat"], len(r["attempts"]), r["regenerations"])
        assert got == MAIN_EXPECTED[scenarios[str(sample.id)]], scenarios[str(sample.id)]


def test_one_request_per_task_with_main_settings(main_run):
    log, requests = main_run
    assert len(requests) == len(MAIN_SCENARIOS)
    assert all(r["max_tokens"] == 24576 and r["attempt"] == 1 for r in requests)
    assert log.eval.metadata["max_tokens"] == 24576 and log.eval.metadata["regenerations"] == 0


def test_tasks_run_in_file_order(main_run):
    log, _ = main_run
    first = [json.loads(l)["task_id"] for l in Path(MAIN_TASKS).read_text().splitlines()[: len(MAIN_SCENARIOS)]]
    assert sorted(str(s.id) for s in log.samples) == sorted(first)


def test_real_token_ids_with_end_of_reasoning_marker(main_run):
    log, _ = main_run
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    close = tok.convert_tokens_to_ids("</think>")
    for sample in log.samples:
        resp = [e for e in sample.events if e.event == "model"][0].call.response
        out = resp["choices"][0]["token_ids"]
        assert tok.decode(resp["prompt_token_ids"]).rstrip().endswith("<think>")
        assert (close in out) == (resp["choices"][0]["finish_reason"] == "stop")
