"""Tests for the meta-reflection pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from metatron.pipelines.meta_reflect import (
    MetaReflectPrepareResult,
    build_meta_reflection_context,
    load_feeds,
)


class TestLoadFeeds:
    def test_loads_from_file(self, tmp_path: Path):
        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({
            "feeds": [
                {"name": "Test", "url": "https://test.com/feed", "category": "tech", "enabled": True},
                {"name": "Old", "url": "https://old.com/feed", "category": "dev", "enabled": False},
            ]
        }))
        feeds = load_feeds(feeds_file)
        assert len(feeds) == 2
        assert feeds[0]["name"] == "Test"

    def test_returns_empty_on_missing_file(self, tmp_path: Path):
        feeds = load_feeds(tmp_path / "nonexistent.json")
        assert feeds == []

    def test_returns_empty_on_invalid_json(self, tmp_path: Path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("not json")
        feeds = load_feeds(bad_file)
        assert feeds == []

    def test_returns_empty_when_no_feeds_key(self, tmp_path: Path):
        f = tmp_path / "feeds.json"
        f.write_text(json.dumps({"other": "data"}))
        feeds = load_feeds(f)
        assert feeds == []

    def test_returns_empty_when_feeds_is_null(self, tmp_path: Path):
        f = tmp_path / "feeds.json"
        f.write_text(json.dumps({"feeds": None}))
        feeds = load_feeds(f)
        assert feeds == []


class TestBuildMetaReflectionContext:
    """Tests for build_meta_reflection_context(config, feeds_path)."""

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_returns_meta_reflect_prepare_result(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": [{"name": "HN", "category": "tech"}]}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert isinstance(result, MetaReflectPrepareResult)

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_returns_all_expected_fields(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": [{"name": "HN", "category": "tech"}]}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert isinstance(result.recentReflections, list)
        assert isinstance(result.recentMetaReflections, list)
        assert isinstance(result.devLog, list)
        assert isinstance(result.userFeedback, list)
        assert isinstance(result.feedSources, list)
        assert isinstance(result.userContext, list)
        assert isinstance(result.previousProposals, list)
        assert isinstance(result.proceduralDefaults, list)
        assert isinstance(result.channels, dict)
        assert result.error is None

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_loads_feed_sources(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": [
            {"name": "HN", "category": "tech"},
            {"name": "Ars", "category": "tech"},
        ]}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert len(result.feedSources) == 2
        assert result.feedSources[0]["name"] == "HN"

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_includes_feedback_analysis_when_available(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        summary = "Feedback analysis (2026-03-18): 42 signals. Highest engagement: HN (80%)."

        def mock_recall(query, tags=None, limit=20):
            if tags and "metatron:feedback-analysis" in tags:
                return {"memories": [{"content": summary}], "total": 1}
            return {"memories": [], "total": 0}

        automem.recall_memories.side_effect = mock_recall
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": []}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert result.feedbackAnalysis == summary

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_handles_automem_down(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": []}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        # All memory recalls should gracefully degrade to empty
        assert result.recentReflections == []
        assert result.recentMetaReflections == []
        assert result.devLog == []
        assert result.userContext == []
        assert result.error is None  # individual failures are warnings, not errors

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_channels_includes_reflections(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": []}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert "reflections" in result.channels

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_no_feeds_path_uses_default(
        self, mock_automem_factory, env_with_required,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}
        mock_automem_factory.return_value = automem

        # feeds_path=None should not crash (uses default path, may be empty)
        result = build_meta_reflection_context(config)
        assert isinstance(result, MetaReflectPrepareResult)
        assert result.error is None

    @patch("metatron.pipelines.meta_reflect.create_automem_client")
    def test_populates_previous_proposals(
        self, mock_automem_factory, env_with_required, tmp_path,
    ):
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()

        def mock_recall(query, tags=None, limit=20):
            if tags and "metatron:self-dev:proposal" in tags:
                return {
                    "memories": [
                        {"content": "Proposal: add BBC feed"},
                        {"content": "Proposal: tune reflection prompts"},
                    ],
                    "total": 2,
                }
            return {"memories": [], "total": 0}

        automem.recall_memories.side_effect = mock_recall
        mock_automem_factory.return_value = automem

        feeds_file = tmp_path / "feeds.json"
        feeds_file.write_text(json.dumps({"feeds": []}))

        result = build_meta_reflection_context(config, feeds_path=feeds_file)
        assert len(result.previousProposals) == 2
        assert "BBC feed" in result.previousProposals[0]
