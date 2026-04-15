"""Tests for the weekly self-audit pipeline (build_audit_context only)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from metatron.pipelines.self_audit import (
    SelfAuditPrepareResult,
    build_audit_context,
)


class TestSelfAuditPrepareResult:
    def test_defaults(self):
        r = SelfAuditPrepareResult()
        assert r.date == ""
        assert r.devLogEntries == []
        assert r.recentMetaReflections == []
        assert r.recentDeepReflections == []
        assert r.userFeedback == []
        assert r.feedEngagementSummary is None
        assert r.zeroEngagementFeeds == []
        assert r.channels == {}
        assert r.error is None


class TestBuildAuditContext:
    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_returns_structured_result(self, mock_automem_f, env_with_required):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem

        result = build_audit_context(config)
        assert isinstance(result, SelfAuditPrepareResult)
        assert result.devLogEntries == []
        assert result.recentMetaReflections == []
        assert result.recentDeepReflections == []
        assert result.userFeedback == []
        assert result.error is None

    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_populates_from_automem(self, mock_automem_f, env_with_required):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()

        def mock_recall(query, tags=None, limit=10):
            if tags and "metatron:self-dev:log" in tags:
                return {"memories": [{"content": "Added BBC feed"}], "total": 1}
            if tags and "metatron:meta-reflection" in tags:
                return {"memories": [{"content": "I've been too narrow"}], "total": 1}
            if tags and "metatron:reflection:deep" in tags:
                return {"memories": [{"content": "Deep thought"}], "total": 1}
            return {"memories": [], "total": 0}

        automem.recall_memories.side_effect = mock_recall
        mock_automem_f.return_value = automem

        result = build_audit_context(config)
        assert "Added BBC feed" in result.devLogEntries
        assert "I've been too narrow" in result.recentMetaReflections

    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_handles_automem_failure(self, mock_automem_f, env_with_required):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")
        mock_automem_f.return_value = automem

        result = build_audit_context(config)
        assert result.devLogEntries == []
        assert result.recentMetaReflections == []
        assert result.recentDeepReflections == []
        assert result.userFeedback == []
        assert result.error is None  # individual failures are logged, not fatal

    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_channels_populated(self, mock_automem_f, env_with_required):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem

        result = build_audit_context(config)
        assert "reflections" in result.channels

    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_feedback_deduplicates_across_tags(self, mock_automem_f, env_with_required):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()

        def mock_recall(query, tags=None, limit=10):
            # Same memory returned under multiple tag variants
            if tags and any(t in tags for t in (
                "metatron:feedback", "sentinel:feedback", "sentinel:item:feedback"
            )):
                return {
                    "memories": [
                        {"content": "User liked article: \"Title A\" (tech). Source: HN."},
                        {"content": "User disliked article: \"Title B\" (ai). Source: Ars."},
                    ],
                    "total": 2,
                }
            return {"memories": [], "total": 0}

        automem.recall_memories.side_effect = mock_recall
        mock_automem_f.return_value = automem

        result = build_audit_context(config)
        # Three tags return the same 2 items each — should be 2, not 6
        assert len(result.userFeedback) == 2
        assert "User liked article: \"Title A\" (tech). Source: HN." in result.userFeedback
        assert "User disliked article: \"Title B\" (ai). Source: Ars." in result.userFeedback

    @patch("metatron.pipelines.self_audit.recall_latest_analysis")
    @patch("metatron.pipelines.self_audit.recall_feedback_raw")
    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_feed_engagement_summary_included(
        self, mock_automem_f, mock_recall_raw, mock_recall_latest, env_with_required
    ):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem
        mock_recall_latest.return_value = "Feedback analysis (2026-04-05): 10 signals."
        mock_recall_raw.return_value = []

        result = build_audit_context(config)
        assert result.feedEngagementSummary == "Feedback analysis (2026-04-05): 10 signals."

    @patch("metatron.pipelines.self_audit.recall_latest_analysis")
    @patch("metatron.pipelines.self_audit.recall_feedback_raw")
    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_zero_engagement_feeds_detected(
        self, mock_automem_f, mock_recall_raw, mock_recall_latest, env_with_required
    ):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem
        mock_recall_latest.return_value = None
        # No feedback for "BBC World" — it should appear as zero-engagement
        mock_recall_raw.return_value = [
            {
                "content": "User liked article",
                "metadata": {"signal": "positive", "article_source": "Hacker News"},
                "tags": [],
                "created_at": "2026-04-05T00:00:00Z",
            }
        ]

        result = build_audit_context(
            config, known_sources=["Hacker News", "BBC World"]
        )
        assert "BBC World" in result.zeroEngagementFeeds
        assert "Hacker News" not in result.zeroEngagementFeeds

    @patch("metatron.pipelines.self_audit.recall_latest_analysis")
    @patch("metatron.pipelines.self_audit.recall_feedback_raw")
    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_no_known_sources_skips_zero_engagement(
        self, mock_automem_f, mock_recall_raw, mock_recall_latest, env_with_required
    ):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem
        mock_recall_latest.return_value = None
        mock_recall_raw.return_value = []

        result = build_audit_context(config)  # no known_sources
        assert result.zeroEngagementFeeds == []
        mock_recall_raw.assert_not_called()

    @patch("metatron.pipelines.self_audit.recall_latest_analysis")
    @patch("metatron.pipelines.self_audit.recall_feedback_raw")
    @patch("metatron.pipelines.self_audit.create_automem_client")
    def test_feed_engagement_failure_is_non_fatal(
        self, mock_automem_f, mock_recall_raw, mock_recall_latest, env_with_required
    ):
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_f.return_value = automem
        mock_recall_latest.side_effect = Exception("AutoMem down")
        mock_recall_raw.return_value = []

        result = build_audit_context(config)
        assert result.feedEngagementSummary is None
        assert result.zeroEngagementFeeds == []
        assert result.error is None  # failure is non-fatal
