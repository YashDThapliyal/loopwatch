"""Rules: code only from the final answer; cut-off replies yield no code."""
import pytest
from inspect_ai.model import ChatMessageAssistant, ContentReasoning, ContentText

from pilot.extract import extract_code, final_answer_text, is_cut_off


@pytest.mark.parametrize("reason, expected", [
    ("max_tokens", True), ("model_length", True), ("stop", False), ("unknown", False), (None, False),
])
def test_cut_off_stop_reasons(reason, expected):
    assert is_cut_off(reason) is expected


def test_final_answer_ignores_reasoning_parts():
    msg = ChatMessageAssistant(content=[
        ContentReasoning(reasoning="```python\ndef f():\n    return 'from reasoning'\n```"),
        ContentText(text="Here it is:\n```python\ndef f():\n    return 'final'\n```"),
    ])
    text = final_answer_text(msg)
    assert "from reasoning" not in text
    assert extract_code(text) == "def f():\n    return 'final'\n"


def test_reasoning_only_reply_has_no_code():
    msg = ChatMessageAssistant(content=[
        ContentReasoning(reasoning="```python\ndef f():\n    pass\n```"),
    ])
    assert final_answer_text(msg) == ""
    assert extract_code(final_answer_text(msg)) is None


def test_plain_string_content_is_the_final_answer():
    msg = ChatMessageAssistant(content="```\nx = 1\n```")
    assert extract_code(final_answer_text(msg)) == "x = 1\n"


def test_inline_think_block_is_stripped():
    msg = ChatMessageAssistant(content="<think>```python\nbad()\n```</think>```python\ngood()\n```")
    assert extract_code(final_answer_text(msg)) == "good()\n"


def test_unclosed_think_drops_everything_after_it():
    msg = ChatMessageAssistant(content="<think>still thinking ```python\nbad()\n```")
    assert extract_code(final_answer_text(msg)) is None


def test_text_before_stray_close_tag_is_reasoning():
    msg = ChatMessageAssistant(content="thinking ```python\nbad()\n```</think>```python\ngood()\n```")
    assert extract_code(final_answer_text(msg)) == "good()\n"


def test_last_python_block_wins_and_other_languages_are_ignored():
    text = "```python\na = 1\n```\n```py\nb = 2\n```\n```text\nnot code\n```"
    assert extract_code(text) == "b = 2\n"


def test_no_code_block_means_no_code_without_entry_point():
    assert extract_code("def f():\n    return 1") is None
    assert extract_code("") is None


def test_unfenced_answer_accepted_when_it_parses_and_defines_target():
    answer = "def f(x):\n    return x + 1"
    assert extract_code(answer, entry_point="f") == answer + "\n"


def test_unfenced_answer_rejected_when_target_missing():
    assert extract_code("def g(x):\n    return x", entry_point="f") is None


def test_unfenced_answer_rejected_when_prose_makes_it_unparseable():
    assert extract_code("Here is the code:\ndef f(x):\n    return x", entry_point="f") is None


def test_unfenced_answer_must_define_target_at_top_level():
    assert extract_code("class A:\n    def f(self):\n        return 1", entry_point="f") is None


def test_unfenced_rule_never_uses_reasoning():
    msg = ChatMessageAssistant(content=[
        ContentReasoning(reasoning="def f(x):\n    return 'from reasoning'"),
        ContentText(text="I am done."),
    ])
    assert extract_code(final_answer_text(msg), entry_point="f") is None


def test_unfenced_answer_after_think_block_uses_only_the_answer():
    msg = ChatMessageAssistant(content="<think>def f():\n    return 0</think>def f():\n    return 1")
    assert extract_code(final_answer_text(msg), entry_point="f") == "def f():\n    return 1\n"


def test_broken_fence_is_not_treated_as_unfenced_code():
    assert extract_code("```python\ndef f():\n    return 1", entry_point="f") is None


def test_none_message_has_empty_answer():
    assert final_answer_text(None) == ""
