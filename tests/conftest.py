"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from metatron.db import Database
from metatron.llm import SameStoryJudge


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    return Database(path=tmp_path / "metatron.db")


@pytest.fixture()
def disabled_judge() -> SameStoryJudge:
    """A judge with no API key — LLM disabled; never invokes the network."""
    return SameStoryJudge(api_key="")
