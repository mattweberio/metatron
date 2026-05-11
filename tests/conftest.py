"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from metatron.db import Database
from metatron.llm import BatchJudge


class _NoopJudge(BatchJudge):
    @property
    def enabled(self) -> bool:  # type: ignore[override]
        return False

    def cluster(self, items):  # type: ignore[override]
        return []


@pytest.fixture()
def db(tmp_path: Path) -> Database:
    return Database(path=tmp_path / "metatron.db")


@pytest.fixture()
def disabled_judge() -> BatchJudge:
    """A judge stub that never invokes the CLI."""
    return _NoopJudge()
