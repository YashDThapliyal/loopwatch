"""MBPP task building: HumanEval format, call rewriting, mutation."""
from mbpp.build import entry_point, make_prompt, make_test, to_task

PROBLEM = {"task_id": 999, "prompt": "Write a  function to add two numbers.",
           "code": "import math\ndef add_two(a, b):\n  return a + b\n",
           "test_imports": ["import math"],
           "test_list": ["assert add_two(1, 2) == 3", "assert add_two (2, 2)==4", "assert math.isclose(add_two(0.1, 0.2), 0.3)"]}


def test_format_and_rewrite():
    assert entry_point(PROBLEM) == "add_two"
    prompt = make_prompt(PROBLEM, "add_two")
    assert prompt.startswith("\ndef add_two(a, b):\n") and '""" Write a function to add two numbers.' in prompt
    test = make_test(PROBLEM, "add_two")
    assert test.startswith("import math\n") and "def check(candidate):" in test
    assert "add_two" not in test and test.count("candidate(") == 3


def test_to_task_mutates_one_simple_assert():
    task, why = to_task(PROBLEM)
    assert why == "ok" and task["task_id"] == "MBPP/999"
    assert task["tests"]["oneoff"] != task["tests"]["original"]
    assert task["changed_assert"]["wrong"] in ("4", "5")
