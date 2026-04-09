"""Tests for FeedFetcher — REQ-9 through REQ-12, REQ-19, REQ-20."""

from __future__ import annotations

from datetime import datetime, timezone
from time import struct_time
from unittest.mock import MagicMock, patch

import pytest

from metatron.infra.feeds import FeedFetcher, create_feed_fetcher
from metatron.models import FeedItem


@pytest.fixture()
def fetcher() -> FeedFetcher:
    """A default FeedFetcher for testing."""
    return FeedFetcher(timeout=30, max_per_feed=10)


def _make_entry(
    title: str = "Title",
    link: str = "https://example.com",
    summary: str = "Summary text",
    published_parsed: struct_time | None = None,
) -> MagicMock:
    """Create a mock feedparser entry."""
    entry = MagicMock()
    entry.title = title
    entry.link = link
    entry.summary = summary
    if published_parsed is not None:
        entry.published_parsed = published_parsed
    else:
        del entry.published_parsed
    return entry


def _make_published_parsed(
    year: int = 2026, month: int = 3, day: int = 3
) -> struct_time:
    """Create a struct_time for published_parsed."""
    return struct_time((year, month, day, 12, 0, 0, 0, 0, 0))


def _make_feed_config(
    name: str = "Test Feed",
    url: str = "https://feed.example.com/rss",
    category: str = "tech",
) -> dict:
    return {"name": name, "url": url, "category": category}


class TestConstructor:
    """REQ-10: FeedFetcher accepts timeout and max_per_feed."""

    def test_stores_timeout(self, fetcher: FeedFetcher) -> None:
        assert fetcher.timeout == 30

    def test_stores_max_per_feed(self, fetcher: FeedFetcher) -> None:
        assert fetcher.max_per_feed == 10


class TestFetchFeed:
    """REQ-9, REQ-11: fetch_feed returns FeedItem list."""

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_fetch_succeeds(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = _make_entry(
            title="Article 1",
            link="https://a.com/1",
            summary="Some text",
            published_parsed=_make_published_parsed(),
        )
        mock_parse.return_value = MagicMock(bozo=False, entries=[entry])

        items = fetcher.fetch_feed(_make_feed_config())

        assert len(items) == 1
        assert items[0].title == "Article 1"
        assert items[0].url == "https://a.com/1"
        assert items[0].summary == "Some text"
        assert items[0].source == "Test Feed"
        assert items[0].category == "tech"
        assert items[0].published is not None

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_malformed_feed_returns_empty(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        """REQ-11: Graceful handling of malformed feeds."""
        mock_parse.return_value = MagicMock(bozo=True, entries=[])
        items = fetcher.fetch_feed(_make_feed_config())
        assert items == []

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_bozo_with_entries_still_returns(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = _make_entry()
        mock_parse.return_value = MagicMock(bozo=True, entries=[entry])
        items = fetcher.fetch_feed(_make_feed_config())
        assert len(items) == 1

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_strips_html_from_summary(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = _make_entry(summary="<p>Hello <b>world</b></p>")
        mock_parse.return_value = MagicMock(bozo=False, entries=[entry])

        items = fetcher.fetch_feed(_make_feed_config())
        assert items[0].summary == "Hello world"

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_truncates_long_summary(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = _make_entry(summary="A" * 600)
        mock_parse.return_value = MagicMock(bozo=False, entries=[entry])

        items = fetcher.fetch_feed(_make_feed_config())
        assert len(items[0].summary) == 500

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_respects_max_per_feed(self, mock_parse: MagicMock) -> None:
        fetcher = FeedFetcher(timeout=30, max_per_feed=2)
        entries = [_make_entry(title=f"Item {i}") for i in range(5)]
        mock_parse.return_value = MagicMock(bozo=False, entries=entries)

        items = fetcher.fetch_feed(_make_feed_config())
        assert len(items) == 2

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_handles_missing_published(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = _make_entry()
        mock_parse.return_value = MagicMock(bozo=False, entries=[entry])

        items = fetcher.fetch_feed(_make_feed_config())
        assert items[0].published is None

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_handles_missing_title(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry = MagicMock(spec=[])
        entry.link = "https://a.com"
        entry.summary = "text"
        mock_parse.return_value = MagicMock(bozo=False, entries=[entry])

        items = fetcher.fetch_feed(_make_feed_config())
        assert items[0].title == "Untitled"

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_exception_returns_empty(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        mock_parse.side_effect = Exception("network error")
        items = fetcher.fetch_feed(_make_feed_config())
        assert items == []


class TestDeduplicateItems:
    """REQ-12: deduplicate_items as static method for URL-based dedup."""

    def test_removes_duplicates(self) -> None:
        items = [
            FeedItem("A", "https://a.com", "", "s", "c", None),
            FeedItem("B", "https://a.com", "", "s", "c", None),
            FeedItem("C", "https://b.com", "", "s", "c", None),
        ]
        result = FeedFetcher.deduplicate_items(items)
        assert len(result) == 2
        assert result[0].title == "A"
        assert result[1].title == "C"

    def test_keeps_first_occurrence(self) -> None:
        items = [
            FeedItem("First", "https://x.com", "", "s", "c", None),
            FeedItem("Second", "https://x.com", "", "s", "c", None),
        ]
        result = FeedFetcher.deduplicate_items(items)
        assert result[0].title == "First"

    def test_empty_list(self) -> None:
        assert FeedFetcher.deduplicate_items([]) == []


class TestFetchAllFeeds:
    """REQ-9: fetch_all_feeds aggregates and deduplicates."""

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_aggregates_multiple_feeds(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry1 = _make_entry(title="A", link="https://a.com")
        entry2 = _make_entry(title="B", link="https://b.com")
        mock_parse.side_effect = [
            MagicMock(bozo=False, entries=[entry1]),
            MagicMock(bozo=False, entries=[entry2]),
        ]

        feeds = [
            _make_feed_config(name="F1"),
            _make_feed_config(name="F2"),
        ]
        items = fetcher.fetch_all_feeds(feeds)
        assert len(items) == 2

    @patch("metatron.infra.feeds.feedparser.parse")
    def test_deduplicates_across_feeds(
        self, mock_parse: MagicMock, fetcher: FeedFetcher
    ) -> None:
        entry1 = _make_entry(title="A", link="https://same.com")
        entry2 = _make_entry(title="B", link="https://same.com")
        mock_parse.side_effect = [
            MagicMock(bozo=False, entries=[entry1]),
            MagicMock(bozo=False, entries=[entry2]),
        ]

        feeds = [
            _make_feed_config(name="F1"),
            _make_feed_config(name="F2"),
        ]
        items = fetcher.fetch_all_feeds(feeds)
        assert len(items) == 1
        assert items[0].title == "A"


class TestCreateFeedFetcher:
    """REQ-19: Factory function creates fetcher from config."""

    def test_creates_from_config(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        fetcher = create_feed_fetcher(config)
        assert fetcher.timeout == 30
        assert fetcher.max_per_feed == 10


class TestReExports:
    """REQ-20: Classes re-exported from metatron.infra and metatron."""

    def test_import_from_infra(self) -> None:
        from metatron.infra import FeedFetcher, create_feed_fetcher  # noqa: F401

    def test_import_from_metatron(self) -> None:
        from metatron import FeedFetcher, create_feed_fetcher  # noqa: F401
