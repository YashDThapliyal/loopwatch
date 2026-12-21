"""Shared test setup."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from thinking import harness

# The study ran every program with a 5-second limit (thinking.harness.PROGRAM_TIMEOUT_SECONDS). The tests check
# labelling logic, not speed, so they allow more: on a busy machine a correct program can need over 5 seconds
# inside Docker and would be labelled as failed.
TEST_PROGRAM_TIMEOUT_SECONDS = 20
TOKENIZER_DIR = Path(__file__).resolve().parents[1] / "data" / "probe" / "tokenizer"


@pytest.fixture(scope="session", autouse=True)
def lenient_program_timeout() -> Iterator[None]:
    patch = pytest.MonkeyPatch()
    patch.setattr(harness, "PROGRAM_TIMEOUT_SECONDS", TEST_PROGRAM_TIMEOUT_SECONDS)
    yield
    patch.undo()


@pytest.fixture(scope="session")
def dory_tokenizer() -> Path:
    """The local Dory tokenizer copy (not committed); tests that need it skip when it is missing."""
    if not TOKENIZER_DIR.exists():
        pytest.skip("Dory tokenizer missing: run python scripts/fetch_tokenizer.py")
    return TOKENIZER_DIR
