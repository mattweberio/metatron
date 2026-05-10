"""Tests for the feed poller pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import patch

import pytest

from metatron.db import Database
from metatron.dedup import DedupConfig
from metatron.fetcher import FetchedItem
from metatron.llm import SameStoryJudge, Verdict
from metatron.poller import poll_one_feed, refresh_project_now


def _item(
    title: str,
    url: str,
    *,
    source: str = "Outlet",
    summary: str = "",
    published: datetime | None = None,
) -> FetchedItem:
    return FetchedItem(
        title=title,
        source_url=url,
        summary=summary,
        source=source,
        published=published or datetime.now(timezone.utc),
        body="",
    )


@pytest.fixture()
def project_and_feed(db: Database) -> tuple[dict, dict]:
    project = db.create_project("alpha")
    feed = db.add_feed(project["id"], "https://feed.example/rss", "Feed")
    return project, feed


class TestPollOneFeed:
    def test_new_articles_added(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item("Apple announces Vision Pro", "https://a.com/1"),
                _item("Google releases Android update", "https://b.com/2"),
            ]
            stats = poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        assert stats["new_articles"] == 2
        assert stats["duplicates"] == 0
        assert len(db.list_articles(project["id"], deduped=False)) == 2

    def test_exact_duplicate_skipped(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item("Hello world", "https://a.com/1"),
            ]
            poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
            mock_parse.return_value = [
                _item("Hello world", "https://a.com/1"),
            ]
            stats = poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        assert stats["new_articles"] == 0
        assert stats["duplicates"] == 1

    def test_url_canonicalization_collapses_utm_dupes(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        _, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item("Hello", "https://a.com/1"),
            ]
            poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
            mock_parse.return_value = [
                _item("Hello", "https://a.com/1?utm_source=rss"),
            ]
            stats = poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        assert stats["duplicates"] == 1
        assert stats["new_articles"] == 0

    def test_cross_outlet_same_title_clusters(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item("BREAKING: Apple announces Vision Pro", "https://a.com/1", source="A"),
                _item("Apple announces Vision Pro", "https://b.com/2", source="B"),
            ]
            stats = poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        assert stats["new_articles"] == 1
        assert stats["cluster_joins"] == 1
        # The cluster should have both members
        deduped = db.list_articles(project["id"], deduped=True)
        assert len(deduped) == 1
        all_articles = db.list_articles(project["id"], deduped=False)
        assert len(all_articles) == 2

    def test_feed_fetch_failure_records_error(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        _, feed = project_and_feed
        from metatron.fetcher import FeedFetchError

        with patch("metatron.poller.parse_feed", side_effect=FeedFetchError("network")):
            stats = poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        assert stats["new_articles"] == 0
        refreshed = db.get_feed(feed["id"])
        assert refreshed is not None
        assert "network" in (refreshed["last_error"] or "")

    def test_successful_poll_clears_error(
        self,
        db: Database,
        project_and_feed: tuple[dict, dict],
        disabled_judge: SameStoryJudge,
    ) -> None:
        _, feed = project_and_feed
        from metatron.fetcher import FeedFetchError

        with patch("metatron.poller.parse_feed", side_effect=FeedFetchError("boom")):
            poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        with patch("metatron.poller.parse_feed", return_value=[]):
            poll_one_feed(feed, db, disabled_judge, DedupConfig(), 30)
        refreshed = db.get_feed(feed["id"])
        assert refreshed is not None
        assert refreshed["last_error"] is None


class TestRefreshProjectNow:
    def test_polls_all_enabled_feeds(
        self,
        db: Database,
        disabled_judge: SameStoryJudge,
    ) -> None:
        project = db.create_project("alpha")
        db.add_feed(project["id"], "https://feed1/rss", "Feed1")
        db.add_feed(project["id"], "https://feed2/rss", "Feed2")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_item("hi", "https://a/1")]
            stats = refresh_project_now(project["id"], db, disabled_judge, DedupConfig(), 30)
        assert stats["polled"] == 2
