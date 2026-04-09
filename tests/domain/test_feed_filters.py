"""Tests for feed_filters — REQ-16, REQ-17, REQ-20."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from metatron.domain.feed_filters import dedup_cross_outlet, filter_previously_shown, filter_recent
from metatron.models import FeedItem


def _make_item(
    url: str = "https://example.com",
    source: str = "Test Feed",
    published: datetime | None = None,
) -> FeedItem:
    return FeedItem(
        title="Title",
        url=url,
        summary="",
        source=source,
        category="tech",
        published=published,
    )


class TestFilterPreviouslyShown:
    """REQ-16, REQ-17: filter_previously_shown with per-type dedup windows."""

    def test_passes_unseen_items(self) -> None:
        items = [_make_item(url="https://new.com")]
        shown_urls: dict[str, str] = {"https://old.com": "2026-03-01"}

        result = filter_previously_shown(items, shown_urls)
        assert len(result) == 1
        assert result[0].url == "https://new.com"

    def test_empty_shown_urls_returns_all(self) -> None:
        items = [_make_item(), _make_item(url="https://b.com")]
        result = filter_previously_shown(items, {})
        assert len(result) == 2

    def test_filters_recently_shown_article(self) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        items = [_make_item(url="https://shown.com")]
        shown_urls = {"https://shown.com": today}

        result = filter_previously_shown(items, shown_urls, article_dedup_hours=48)
        assert len(result) == 0

    def test_allows_old_article_through(self) -> None:
        old_date = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()
        items = [_make_item(url="https://shown.com")]
        shown_urls = {"https://shown.com": old_date}

        result = filter_previously_shown(items, shown_urls, article_dedup_hours=48)
        assert len(result) == 1

    def test_filters_podcast_for_full_window(self) -> None:
        """REQ-17: Podcasts filtered for full window regardless of hours."""
        old_date = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()
        items = [_make_item(url="https://podcast.com/ep1", source="My Podcast")]
        shown_urls = {"https://podcast.com/ep1": old_date}

        result = filter_previously_shown(
            items,
            shown_urls,
            podcast_sources={"My Podcast"},
            article_dedup_hours=48,
        )
        assert len(result) == 0

    def test_article_not_filtered_as_podcast(self) -> None:
        old_date = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()
        items = [_make_item(url="https://article.com", source="Blog")]
        shown_urls = {"https://article.com": old_date}

        result = filter_previously_shown(
            items,
            shown_urls,
            podcast_sources={"My Podcast"},
            article_dedup_hours=48,
        )
        assert len(result) == 1

    def test_no_date_filters_conservatively(self) -> None:
        items = [_make_item(url="https://shown.com")]
        shown_urls = {"https://shown.com": ""}

        result = filter_previously_shown(items, shown_urls)
        assert len(result) == 0

    def test_invalid_date_filters_conservatively(self) -> None:
        items = [_make_item(url="https://shown.com")]
        shown_urls = {"https://shown.com": "not-a-date"}

        result = filter_previously_shown(items, shown_urls)
        assert len(result) == 0

    def test_mixed_items(self) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        old_date = (datetime.now(timezone.utc).date() - timedelta(days=5)).isoformat()

        items = [
            _make_item(url="https://new.com"),
            _make_item(url="https://recent.com"),
            _make_item(url="https://old.com"),
        ]
        shown_urls = {
            "https://recent.com": today,
            "https://old.com": old_date,
        }

        result = filter_previously_shown(items, shown_urls, article_dedup_hours=48)
        urls = [i.url for i in result]
        assert "https://new.com" in urls
        assert "https://recent.com" not in urls
        assert "https://old.com" in urls


class TestFilterRecent:
    """REQ-16: filter_recent by publish time."""

    def test_keeps_recent_items(self) -> None:
        recent = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=2)
        items = [_make_item(published=recent)]

        result = filter_recent(items, hours=8)
        assert len(result) == 1

    def test_removes_old_items(self) -> None:
        old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=24)
        items = [_make_item(published=old)]

        result = filter_recent(items, hours=8)
        assert len(result) == 0

    def test_keeps_items_without_published_date(self) -> None:
        items = [_make_item(published=None)]

        result = filter_recent(items, hours=8)
        assert len(result) == 1

    def test_respects_per_feed_hours(self) -> None:
        age = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=100)
        items = [_make_item(source="Podcast Feed", published=age)]

        # Default 8h would filter, but per-feed 168h keeps it
        result = filter_recent(items, hours=8, feed_hours={"Podcast Feed": 168})
        assert len(result) == 1

    def test_per_feed_hours_does_not_affect_others(self) -> None:
        old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=24)
        items = [_make_item(source="Other Feed", published=old)]

        result = filter_recent(items, hours=8, feed_hours={"Podcast Feed": 168})
        assert len(result) == 0

    def test_mixed_items(self) -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        items = [
            _make_item(url="https://recent.com", published=now - timedelta(hours=2)),
            _make_item(url="https://old.com", published=now - timedelta(hours=24)),
            _make_item(url="https://no-date.com", published=None),
        ]

        result = filter_recent(items, hours=8)
        urls = [i.url for i in result]
        assert "https://recent.com" in urls
        assert "https://old.com" not in urls
        assert "https://no-date.com" in urls


class TestReExports:
    """REQ-20: Functions re-exported from metatron.domain and metatron."""

    def test_import_from_domain(self) -> None:
        from metatron.domain import filter_previously_shown, filter_recent  # noqa: F401

    def test_import_from_metatron(self) -> None:
        from metatron import filter_previously_shown, filter_recent  # noqa: F401


# ---------------------------------------------------------------------------
# dedup_cross_outlet
# ---------------------------------------------------------------------------


def _make_articles() -> list[FeedItem]:
    """Create a realistic set of articles with cross-outlet duplicates."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    return [
        FeedItem(title="Claude 4 Released by Anthropic", url="https://tc.com/1", summary="Big release", source="TechCrunch", category="ai", published=now),
        FeedItem(title="TypeScript 6 Adds Pattern Matching", url="https://dev.to/1", summary="New feature", source="Dev.to", category="dev", published=now),
        FeedItem(title="Anthropic Launches Claude 4 Model", url="https://ars.com/1", summary="New model", source="Ars Technica", category="ai", published=now),
        FeedItem(title="React 20 Released", url="https://react.dev/1", summary="Framework update", source="React Blog", category="dev", published=now),
        FeedItem(title="Claude 4 — Anthropic's New AI", url="https://verge.com/1", summary="AI news", source="The Verge", category="ai", published=now),
    ]


class TestDedupCrossOutlet:
    """Cross-outlet dedup using Haiku."""

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_removes_duplicates_keeps_first(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        # Haiku identifies items 0, 2, 4 as the same story (Claude 4)
        mock_haiku.return_value = json.dumps({"groups": [[0, 2, 4]]})

        result = dedup_cross_outlet(items)

        assert len(result) == 3
        # Keeps first from the group (TechCrunch) + the 2 unique items
        assert result[0].source == "TechCrunch"
        assert result[1].source == "Dev.to"
        assert result[2].source == "React Blog"

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_no_duplicates_returns_all(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        mock_haiku.return_value = json.dumps({"groups": []})

        result = dedup_cross_outlet(items)
        assert len(result) == len(items)

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_haiku_failure_returns_unchanged(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        mock_haiku.return_value = None  # Haiku failed

        result = dedup_cross_outlet(items)
        assert result == items

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_haiku_invalid_json_returns_unchanged(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        mock_haiku.return_value = "Not JSON at all"

        result = dedup_cross_outlet(items)
        assert result == items

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_multiple_groups(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        # Two groups: Claude 4 (0,2,4) and hypothetical duplicate (1,3)
        mock_haiku.return_value = json.dumps({"groups": [[0, 2, 4], [1, 3]]})

        result = dedup_cross_outlet(items)
        assert len(result) == 2  # One from each group
        assert result[0].source == "TechCrunch"  # First from group 1
        assert result[1].source == "Dev.to"      # First from group 2

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_single_item_returns_unchanged(self, mock_haiku: MagicMock) -> None:
        items = [_make_articles()[0]]
        result = dedup_cross_outlet(items)
        assert result == items
        mock_haiku.assert_not_called()

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_empty_list_returns_empty(self, mock_haiku: MagicMock) -> None:
        result = dedup_cross_outlet([])
        assert result == []
        mock_haiku.assert_not_called()

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_invalid_indices_ignored(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        # Index 99 is out of range — should be ignored
        mock_haiku.return_value = json.dumps({"groups": [[0, 99, 2]]})

        result = dedup_cross_outlet(items)
        # Only 0 and 2 are valid, so item at index 2 is removed
        assert len(result) == 4

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_handles_markdown_fenced_json(self, mock_haiku: MagicMock) -> None:
        items = _make_articles()
        mock_haiku.return_value = '```json\n{"groups": [[0, 2]]}\n```'

        result = dedup_cross_outlet(items)
        assert len(result) == 4  # 5 - 1 removed

    @patch("metatron.domain.feed_filters.ask_haiku")
    def test_handles_explanation_text_after_fence(self, mock_haiku: MagicMock) -> None:
        # Haiku sometimes adds explanation text after the closing fence
        items = _make_articles()
        mock_haiku.return_value = (
            '```json\n{"groups": [[0, 2]]}\n```\n'
            "I identified articles 0 and 2 as duplicates because they cover the same story."
        )

        result = dedup_cross_outlet(items)
        assert len(result) == 4  # 5 - 1 removed
