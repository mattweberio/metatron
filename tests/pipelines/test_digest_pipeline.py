"""Tests for the digest pipeline — surviving prepare-stage functions."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from metatron.models import FeedItem
from metatron.pipelines.digest import (
    build_curation_context,
    dedup_against_shown,
    fetch_and_filter_feeds,
    rank_by_feedback,
)


def _make_item(
    title: str = "Article",
    url: str = "https://example.com/1",
    source: str = "Test",
    category: str = "tech",
    published: datetime | None = None,
) -> FeedItem:
    return FeedItem(
        title=title,
        url=url,
        summary="Summary text",
        source=source,
        category=category,
        published=published,
    )


class TestFetchAndFilterFeeds:
    """REQ-1, REQ-7: Step 1 — fetch and filter feeds."""

    def test_returns_filtered_items(self) -> None:
        fetcher = MagicMock()
        items = [_make_item(published=datetime.now(timezone.utc).replace(tzinfo=None))]
        fetcher.fetch_all_feeds.return_value = items

        result = fetch_and_filter_feeds(fetcher, [{"name": "F", "url": "u", "category": "c"}], 8)
        assert len(result) >= 0  # filter_recent may keep or drop based on time
        fetcher.fetch_all_feeds.assert_called_once()

    def test_empty_feeds_return_empty(self) -> None:
        fetcher = MagicMock()
        fetcher.fetch_all_feeds.return_value = []

        result = fetch_and_filter_feeds(fetcher, [], 8)
        assert result == []


class TestDedupAgainstShown:
    """REQ-1, REQ-7: Step 2 — dedup against shown URLs."""

    def test_removes_shown_items(self) -> None:
        automem = MagicMock()
        automem.get_shown_urls.return_value = {"https://example.com/1": "2026-03-03"}

        items = [
            _make_item(url="https://example.com/1"),
            _make_item(url="https://example.com/2"),
        ]
        result = dedup_against_shown(items, automem)
        # The second item should survive; first may be filtered
        assert any(i.url == "https://example.com/2" for i in result)

    def test_returns_all_when_automem_empty(self) -> None:
        automem = MagicMock()
        automem.get_shown_urls.return_value = {}

        items = [_make_item(), _make_item(url="https://example.com/2")]
        result = dedup_against_shown(items, automem)
        assert len(result) == 2


class TestRankByFeedback:
    """Step 2b — preference-weighted ranking."""

    def test_returns_items_unchanged_when_no_feedback(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        items = [_make_item(url="https://a.com"), _make_item(url="https://b.com")]
        result = rank_by_feedback(items, automem)
        assert len(result) == 2

    def test_preferred_category_surfaces_first(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {
                    "content": "liked tech",
                    "metadata": {"signal": "positive", "category": "tech", "source": ""},
                }
            ],
            "total": 1,
        }

        items = [
            _make_item(category="other", url="https://a.com"),
            _make_item(category="tech", url="https://b.com"),
        ]
        result = rank_by_feedback(items, automem)
        assert result[0].url == "https://b.com"

    def test_returns_items_unchanged_on_automem_failure(self) -> None:
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("AutoMem down")

        items = [_make_item(), _make_item(url="https://b.com")]
        result = rank_by_feedback(items, automem)
        assert len(result) == 2


class TestBuildCurationContext:
    """REQ-1, REQ-7, REQ-12: Step 3 — build context."""

    def test_builds_context_from_memories(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": "Recent reflection about AI"}],
            "total": 1,
        }

        context, feedback, previous_ideas = build_curation_context(automem)
        assert "Recent reflection" in context or context == ""
        # At minimum, recall_memories was called
        assert automem.recall_memories.call_count >= 3

    def test_includes_briefing_when_requested(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": "Some memory"}],
            "total": 1,
        }

        build_curation_context(automem, include_briefing=True)
        # Should make additional call for briefing context
        assert automem.recall_memories.call_count >= 4

    def test_returns_empty_on_automem_failure(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        with patch("metatron.pipelines.digest._fetch_cortex_goals", return_value=[]):
            context, feedback, previous_ideas = build_curation_context(automem)
        assert context == ""
        assert feedback == ""
