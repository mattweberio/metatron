"""Tests for the learn pipeline — build_learn_context only.

The generate_question, post_question_to_slack, mark_question_asked, and
run_learn functions have been moved to the Cortex executor. This file tests
build_learn_context which gathers context for the executor.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from metatron.pipelines.learn import (
    LearnPrepareResult,
    build_learn_context,
)


class TestBuildLearnContext:
    """build_learn_context gathers asked questions and known answers."""

    @patch("metatron.pipelines.learn.create_automem_client")
    def test_returns_asked_and_answers(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        # ADR-42: dual-tag migration — each recall_with_legacy_tags makes 2 calls
        automem.recall_memories.side_effect = [
            # asked questions — metatron:learn:asked
            {"memories": [{"content": "What is your favorite language?"}], "total": 1},
            # asked questions — sentinel:learn:asked (legacy)
            {"memories": [], "total": 0},
            # known answers — metatron:learn:answer
            {"memories": [{"content": "User likes TypeScript"}], "total": 1},
            # known answers — sentinel:learn:answer (legacy)
            {"memories": [], "total": 0},
        ]
        mock_automem_factory.return_value = automem

        result = build_learn_context(config)

        assert isinstance(result, LearnPrepareResult)
        assert len(result.previouslyAsked) == 1
        assert len(result.knownAnswers) == 1
        assert "favorite language" in result.previouslyAsked[0]

    @patch("metatron.pipelines.learn.create_automem_client")
    def test_returns_empty_on_no_memories(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        result = build_learn_context(config)

        assert result.previouslyAsked == []
        assert result.knownAnswers == []

    @patch("metatron.pipelines.learn.create_automem_client")
    def test_includes_learn_channel(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from metatron.config import MetatronConfig

        monkeypatch.setenv("SLACK_CHANNEL_LEARN", "C-LEARN")
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        result = build_learn_context(config)

        assert result.channels.get("learn") == "C-LEARN"

    @patch("metatron.pipelines.learn.create_automem_client")
    def test_recall_failure_does_not_crash(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("AutoMem down")
        mock_automem_factory.return_value = automem

        result = build_learn_context(config)

        # Should return empty lists, not crash
        assert result.previouslyAsked == []
        assert result.knownAnswers == []


class TestReturnTypes:
    """Result is a typed dataclass with expected fields."""

    def test_result_has_expected_fields(self) -> None:
        result = LearnPrepareResult()
        assert result.date == ""
        assert result.knownAnswers == []
        assert result.previouslyAsked == []
        assert result.channels == {}
        assert result.error is None
