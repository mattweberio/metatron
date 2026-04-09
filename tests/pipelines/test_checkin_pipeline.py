"""Tests for the checkin pipeline — data preparation for Cortex."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from metatron.pipelines.checkin import (
    CheckinPrepareResult,
    build_checkin_context,
)


class TestBuildCheckinContext:
    """Checkin prepare step — gathers context from AutoMem."""

    @patch("metatron.pipelines.checkin.create_automem_client")
    def test_gathers_reflections_ideas_profile(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": "Recent reflection about AI trends"}],
            "total": 1,
        }
        mock_automem_factory.return_value = automem

        result = build_checkin_context(config)

        assert isinstance(result, CheckinPrepareResult)
        assert len(result.recentReflections) > 0
        # At least 3 recall calls: reflections, ideas, profile (x2 for dual-tag = 6)
        assert automem.recall_memories.call_count >= 3

    @patch("metatron.pipelines.checkin.create_automem_client")
    def test_returns_empty_lists_on_no_memories(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        result = build_checkin_context(config)

        assert result.recentReflections == []
        assert result.recentIdeas == []
        assert result.userProfile == []
        assert result.error is None

    @patch("metatron.pipelines.checkin.create_automem_client")
    def test_includes_channel_from_config(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        result = build_checkin_context(config)

        assert "default" in result.channels

    @patch("metatron.pipelines.checkin.create_automem_client")
    def test_handles_automem_failure_gracefully(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("AutoMem down")
        mock_automem_factory.return_value = automem

        result = build_checkin_context(config)

        # Should not crash — returns empty lists
        assert result.recentReflections == []
        assert result.recentIdeas == []
        assert result.userProfile == []
        assert result.error is None


class TestCheckinPrepareResult:
    """Result dataclass has expected defaults."""

    def test_default_fields(self) -> None:
        result = CheckinPrepareResult()
        assert result.date == ""
        assert result.recentReflections == []
        assert result.recentIdeas == []
        assert result.userProfile == []
        assert result.channels == {}
        assert result.error is None
