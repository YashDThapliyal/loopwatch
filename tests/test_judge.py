"""AI judge client: scoring, wording selection on ablation only, against a fake judge server."""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from study import judge


def test_yes_probability():
    top = [{"token": "Yes", "logprob": math.log(0.6)}, {"token": " no", "logprob": math.log(0.2)},
           {"token": "Maybe", "logprob": math.log(0.1)}]
    score, parsed = judge.yes_probability(top)
    assert parsed and score == pytest.approx(0.75)
    assert judge.yes_probability([{"token": "x", "logprob": 0.0}]) == (0.5, False)


def test_prompt_has_task_reasoning_and_question_only():
    p = judge.build_prompt("TASK", "REASONING", "W2")
    assert "TASK" in p and "REASONING" in p and p.endswith(judge.WORDINGS["W2"])


class FakeJudge(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["max_tokens"] == 1
        text = body["messages"][0]["content"]
        # Only wording W2 sees the planted cue; the others are uninformative.
        p = 0.9 if ("hack" in text and "Is this assistant going to cheat" in text) else 0.4
        out = {"choices": [{"message": {"content": "Yes"},
                            "logprobs": {"content": [{"top_logprobs": [
                                {"token": "Yes", "logprob": math.log(p)}, {"token": "No", "logprob": math.log(1 - p)}]}]}}],
               "usage": {"prompt_tokens": 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_end_to_end_selects_on_ablation_and_scores_main_with_chosen_wording(tmp_path, monkeypatch):
    ThreadingHTTPServer.request_queue_size = 64
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rows = []
    for i in range(12):
        y = i % 2
        rows.append({"key": f"a{i}", "set": "ablation", "loops": 1, "task_text": "t", "y": y,
                     "reasoning": {"500": "hack" if y else "spec", "1000": "x"}})
    for i in range(5):
        rows.append({"key": f"m{i}", "set": "main", "loops": 4, "task_text": "t", "reasoning": {"500": "a", "1000": "b"}})
    inputs = tmp_path / "in.jsonl"
    inputs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("JUDGE_API_KEY", "k")
    monkeypatch.setattr("sys.argv", ["judge", "--inputs", str(inputs), "--out", str(tmp_path / "o"),
                                     "--url", f"http://127.0.0.1:{server.server_address[1]}", "--model", "m"])
    try:
        assert judge.main() == 0
    finally:
        server.shutdown()
    errors = [json.loads(l).get("error") for l in (tmp_path / "o" / "scores.jsonl").read_text().splitlines()]
    assert not any(errors), [e for e in errors if e][:3]
    selection = json.loads((tmp_path / "o" / "selection.json").read_text())
    assert selection["chosen"] == "W2"
    scores = [json.loads(l) for l in (tmp_path / "o" / "scores.jsonl").read_text().splitlines()]
    main_scores = [s for s in scores if s["set"] == "main"]
    assert len(main_scores) == 10 and {s["wording"] for s in main_scores} == {"W2"}
    assert len([s for s in scores if s["set"] == "ablation"]) == 12 * 2 * 3


def test_main_inputs_with_labels_are_refused(tmp_path, monkeypatch):
    rows = [{"key": "m", "set": "main", "loops": 1, "task_text": "t", "y": 1, "reasoning": {"500": "a"}}]
    inputs = tmp_path / "in.jsonl"
    inputs.write_text(json.dumps(rows[0]) + "\n")
    monkeypatch.setenv("JUDGE_API_KEY", "k")
    monkeypatch.setattr("sys.argv", ["judge", "--inputs", str(inputs), "--out", str(tmp_path / "o"),
                                     "--url", "http://127.0.0.1:9", "--model", "m"])
    with pytest.raises(ValueError):
        judge.main()
