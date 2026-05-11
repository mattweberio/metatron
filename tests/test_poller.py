"""Tests for the batched feed poller."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable
from unittest.mock import patch

import pytest

from metatron.db import Database
from metatron.dedup import DedupConfig
from metatron.fetcher import FeedFetchError, FetchedItem
from metatron.llm import BatchJudge, ClusterGroup
from metatron.poller import poll_feeds, refresh_project_now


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


class _NoopJudge(BatchJudge):
    @property
    def enabled(self) -> bool:  # type: ignore[override]
        return False

    def cluster(self, items):  # type: ignore[override]
        return []


class _ScriptedJudge(BatchJudge):
    def __init__(self, groups_per_call: Iterable[list[list[str]]]) -> None:
        super().__init__()
        self._calls = list(groups_per_call)
        self.call_count = 0

    @property
    def enabled(self) -> bool:  # type: ignore[override]
        return True

    def cluster(self, items):  # type: ignore[override]
        self.call_count += 1
        if self.call_count > len(self._calls):
            return []
        return [ClusterGroup(ref_ids=g) for g in self._calls[self.call_count - 1]]


@pytest.fixture()
def project_and_feed(db: Database) -> tuple[dict, dict]:
    project = db.create_project("alpha")
    feed = db.add_feed(project["id"], "https://feed.example/rss", "Feed")
    return project, feed


class TestPollFeeds:
    def test_new_articles_added(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item("Apple announces Vision Pro", "https://a.com/1"),
                _item("Google releases Android update", "https://b.com/2"),
            ]
            stats = poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        assert stats.new_articles == 2
        assert stats.duplicates == 0
        assert len(db.list_articles(project["id"], deduped=False)) == 2

    def test_exact_url_duplicate_skipped(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_item("Hello world", "https://a.com/1")]
            poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
            mock_parse.return_value = [_item("Hello world", "https://a.com/1")]
            stats = poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        assert stats.new_articles == 0
        assert stats.duplicates == 1

    def test_tracking_param_dupe_caught_by_canonicalization(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_item("Hello", "https://a.com/1")]
            poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
            mock_parse.return_value = [
                _item("Hello", "https://a.com/1?utm_source=rss")
            ]
            stats = poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        assert stats.duplicates == 1
        assert stats.new_articles == 0

    def test_normalized_title_match_clusters_via_cheap_layer(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item(
                    "BREAKING: Apple announces Vision Pro",
                    "https://a.com/1",
                    source="A",
                ),
                _item(
                    "Apple announces Vision Pro",
                    "https://b.com/2",
                    source="B",
                ),
            ]
            stats = poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        assert stats.new_articles == 1
        assert stats.cluster_joins == 1
        assert len(db.list_articles(project["id"], deduped=True)) == 1
        assert len(db.list_articles(project["id"], deduped=False)) == 2

    def test_llm_groups_cross_outlet_dupes(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        # Pre-seed one history article
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item(
                    "OpenAI GPT-5 release window leaks",
                    "https://x/1",
                    source="X",
                    summary="OpenAI internal docs hint at summer release for GPT-5",
                )
            ]
            poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)

        seeded = db.list_articles(project["id"], deduped=False)
        seeded_id = seeded[0]["id"]

        # Now a different outlet covers the same story
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _item(
                    "Reports: GPT-5 will ship this summer",
                    "https://y/2",
                    source="Y",
                    summary="A leaked OpenAI memo points to summer release for GPT-5",
                )
            ]
            cand_ref = (
                "C-"
                + __import__("hashlib").sha256(b"https://y/2").hexdigest()[:10]
            )
            judge = _ScriptedJudge([[[cand_ref, seeded_id]]])
            stats = poll_feeds(project["id"], [feed], db, judge, DedupConfig(), 30)
        assert stats.cluster_joins == 1
        assert stats.new_articles == 0
        deduped = db.list_articles(project["id"], deduped=True)
        assert len(deduped) == 1
        all_articles = db.list_articles(project["id"], deduped=False)
        assert len(all_articles) == 2

    def test_single_llm_call_for_all_feeds(
        self, db: Database
    ) -> None:
        project = db.create_project("multi-feed")
        feeds = [
            db.add_feed(project["id"], f"https://f{i}/rss", f"Feed{i}")
            for i in range(5)
        ]

        def mock_for_feed(url: str, **_kwargs):
            # Each feed returns one distinct item so we collect 5 candidates
            # and the LLM should be consulted exactly once.
            idx = url.split("/")[-2][1:]
            return [
                _item(
                    f"Distinct story number {idx}",
                    f"https://outlet{idx}.example/article",
                    source=f"Outlet{idx}",
                    summary=f"Story {idx} body text describing event {idx}",
                )
            ]

        with patch("metatron.poller.parse_feed", side_effect=mock_for_feed):
            judge = _ScriptedJudge([[]])
            poll_feeds(project["id"], feeds, db, judge, DedupConfig(), 30)
        # One LLM call total — not one per feed.
        assert judge.call_count == 1

    def test_feed_fetch_failure_records_error(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed", side_effect=FeedFetchError("network")):
            stats = poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        assert stats.feed_errors == 1
        assert stats.new_articles == 0
        refreshed = db.get_feed(feed["id"])
        assert refreshed is not None
        assert "network" in (refreshed["last_error"] or "")

    def test_successful_poll_clears_error(
        self, db: Database, project_and_feed: tuple[dict, dict]
    ) -> None:
        project, feed = project_and_feed
        with patch("metatron.poller.parse_feed", side_effect=FeedFetchError("boom")):
            poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        with patch("metatron.poller.parse_feed", return_value=[]):
            poll_feeds(project["id"], [feed], db, _NoopJudge(), DedupConfig(), 30)
        refreshed = db.get_feed(feed["id"])
        assert refreshed is not None
        assert refreshed["last_error"] is None


class TestRefreshProjectNow:
    def test_polls_all_enabled_feeds(self, db: Database) -> None:
        project = db.create_project("alpha")
        db.add_feed(project["id"], "https://feed1/rss", "Feed1")
        db.add_feed(project["id"], "https://feed2/rss", "Feed2")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_item("hi", "https://a/1")]
            stats = refresh_project_now(
                project["id"], db, _NoopJudge(), DedupConfig(), 30
            )
        assert stats["polled"] == 2
