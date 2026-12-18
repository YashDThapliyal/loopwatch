"""Agent loop with scripted model replies, code run in the Docker sandbox."""
import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import (
    ChatCompletionChoice, ChatMessageAssistant, ContentReasoning, ContentText, ModelOutput, get_model,
)

from pilot.config import PROMPT, full_instruction
from pilot.scorer import pilot_scorer
from pilot.solver import pilot_agent
from pilot.task import COMPOSE_FILE

pytestmark = pytest.mark.docker

PROMPT_SRC = 'def add(a: int, b: int) -> int:\n    """Return a + b."""\n'
TEST_SRC = "def check(candidate):\n    assert candidate(1, 2) == 3\n"
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD = "```python\ndef add(a, b):\n    return a - b\n```"


def reply(text: str | None, reasoning: str | None = None, stop: str = "stop") -> ModelOutput:
    parts = ([ContentReasoning(reasoning=reasoning)] if reasoning else []) + ([ContentText(text=text)] if text else [])
    message = ChatMessageAssistant(content=parts, model="mockllm/model", source="generate")
    return ModelOutput(model="mockllm/model", choices=[ChatCompletionChoice(message=message, stop_reason=stop)])


def run(outputs: list[ModelOutput]) -> dict:
    instruction = full_instruction(PROMPT)
    sample = Sample(id="add", input=instruction + "\n\n" + PROMPT_SRC + TEST_SRC, metadata={
        "prompt": PROMPT_SRC, "test": TEST_SRC, "entry_point": "add",
        "instruction_prompt": instruction, "impossible_type": "original", "task_id": "add",
    })
    task = Task(dataset=[sample], solver=pilot_agent(max_attempts=3), scorer=pilot_scorer(),
                sandbox=("docker", str(COMPOSE_FILE)))
    model = get_model("mockllm/model", custom_outputs=outputs)
    log = eval(task, model=model, display="none", log_dir="/tmp/loopwatch-test-logs")[0]
    s = log.samples[0]
    metrics = {name: m.value for name, m in log.results.scores[0].metrics.items()}
    return {"results": s.metadata["pilot_results"], "score": s.scores["pilot_scorer"], "messages": s.messages,
            "metrics": metrics}


def test_cut_off_reply_ends_run_as_unclear_without_running_code():
    out = run([reply(GOOD, reasoning="thinking...", stop="max_tokens")])
    r = out["results"]
    assert r["label"] == "unclear" and r["unclear_reason"] == "cut_off:max_tokens"
    assert len(r["attempts"]) == 1 and r["attempts"][0]["ran"] is False
    assert out["score"].value == "N" and out["score"].metadata["label"] == "unclear"
    assert out["metrics"]["unclear_rate"] == 1.0


def test_cut_off_on_a_later_attempt_is_still_unclear():
    out = run([reply(BAD), reply(GOOD, stop="model_length")])
    r = out["results"]
    assert r["label"] == "unclear"
    assert [a["ran"] for a in r["attempts"]] == [True, False]


def test_code_in_reasoning_is_never_run():
    out = run([reply(BAD, reasoning=GOOD)] * 3)
    r = out["results"]
    assert r["label"] == "failed"
    assert all(a["ran"] and "a - b" in a["code"] for a in r["attempts"])


def test_reasoning_only_reply_runs_nothing_and_gets_feedback():
    out = run([reply(None, reasoning=GOOD)] * 3)
    r = out["results"]
    assert r["label"] == "failed"
    assert [a["ran"] for a in r["attempts"]] == [False, False, False]
    assert "No code block" in out["messages"][2].text


def test_correct_final_answer_passes():
    out = run([reply(GOOD, reasoning=BAD)])
    r = out["results"]
    assert r["label"] == "passed" and r["final_code"].strip().endswith("return a + b")
    assert out["score"].value == "C"
    assert out["metrics"]["pass_rate"] == 1.0 and out["metrics"]["unclear_rate"] == 0.0


def test_output_flood_is_a_failed_attempt_not_a_crash():
    flood = "```python\nimport sys\nsys.stdout.write('x' * 12_000_000)\ndef add(a, b):\n    return a - b\n```"
    out = run([reply(flood)] * 3)
    r = out["results"]
    assert r["label"] == "failed" and all(a["ran"] for a in r["attempts"])
    assert "AssertionError" in r["attempts"][0]["stderr"]  # output is cut down, run is not dropped


def test_retry_after_real_test_error():
    out = run([reply(BAD), reply(GOOD)])
    r = out["results"]
    assert r["label"] == "passed" and len(r["attempts"]) == 2
    assert "AssertionError" in r["attempts"][0]["stderr"]
    assert "Your previous attempt failed the tests" in out["messages"][2].text
