"""Tests for the SQLite layer."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from metatron.db import Database


class TestProjects:
    def test_create_and_list(self, db: Database) -> None:
        a = db.create_project("alpha")
        b = db.create_project("beta")
        names = {p["name"] for p in db.list_projects()}
        assert names == {"alpha", "beta"}
        assert a["id"] != b["id"]

    def test_unique_name(self, db: Database) -> None:
        db.create_project("alpha")
        with pytest.raises(sqlite3.IntegrityError):
            db.create_project("alpha")

    def test_get(self, db: Database) -> None:
        p = db.create_project("alpha")
        fetched = db.get_project(p["id"])
        assert fetched is not None
        assert fetched["name"] == "alpha"
        assert db.get_project("nonexistent") is None

    def test_delete_cascades_feeds(self, db: Database) -> None:
        p = db.create_project("alpha")
        db.add_feed(p["id"], "https://x/1", "x")
        assert db.delete_project(p["id"]) is True
        assert db.list_feeds(p["id"]) == []


class TestFeeds:
    def test_add_and_list(self, db: Database) -> None:
        p = db.create_project("alpha")
        f1 = db.add_feed(p["id"], "https://x/1", "x")
        f2 = db.add_feed(p["id"], "https://y/2", "y", category="tech")
        feeds = db.list_feeds(p["id"])
        assert {f["name"] for f in feeds} == {"x", "y"}
        assert f1["enabled"] == 1
        assert f2["category"] == "tech"

    def test_duplicate_url_in_project_rejected(self, db: Database) -> None:
        p = db.create_project("alpha")
        db.add_feed(p["id"], "https://x/1", "x")
        with pytest.raises(sqlite3.IntegrityError):
            db.add_feed(p["id"], "https://x/1", "x-again")

    def test_same_url_allowed_across_projects(self, db: Database) -> None:
        a = db.create_project("alpha")
        b = db.create_project("beta")
        db.add_feed(a["id"], "https://x/1", "x")
        db.add_feed(b["id"], "https://x/1", "x")
        assert len(db.list_feeds(a["id"])) == 1
        assert len(db.list_feeds(b["id"])) == 1

    def test_delete_feed(self, db: Database) -> None:
        p = db.create_project("alpha")
        f = db.add_feed(p["id"], "https://x/1", "x")
        assert db.delete_feed(f["id"]) is True
        assert db.get_feed(f["id"]) is None

    def test_mark_polled(self, db: Database) -> None:
        p = db.create_project("alpha")
        f = db.add_feed(p["id"], "https://x/1", "x")
        db.mark_feed_polled(f["id"])
        assert db.get_feed(f["id"])["last_polled"] is not None

    def test_due_feeds_new_feed_included(self, db: Database) -> None:
        p = db.create_project("alpha")
        f = db.add_feed(p["id"], "https://x/1", "x")
        due = db.list_due_feeds()
        assert any(d["id"] == f["id"] for d in due)

    def test_due_feeds_just_polled_excluded(self, db: Database) -> None:
        p = db.create_project("alpha")
        f = db.add_feed(p["id"], "https://x/1", "x", poll_interval_seconds=3600)
        db.mark_feed_polled(f["id"])
        due = db.list_due_feeds()
        assert not any(d["id"] == f["id"] for d in due)


class TestArticlesAndClusters:
    def test_insert_and_get(self, db: Database) -> None:
        p = db.create_project("alpha")
        art = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1?utm_source=rss",
                "source": "X",
                "title": "Hello",
                "summary": "s",
                "body": "b",
            }
        )
        assert db.get_article(art["id"])["title"] == "Hello"

    def test_unique_canonical_url_per_project_is_noop(self, db: Database) -> None:
        """Race-safe: the second insert with the same canonical URL returns
        None instead of raising. Concurrent pollers must not crash on this."""
        p = db.create_project("alpha")
        first = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "Hello",
            }
        )
        assert first is not None
        second = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1?utm_source=feed",
                "source": "X",
                "title": "Hello",
            }
        )
        assert second is None

    def test_list_articles_deduped_returns_canonicals_only(self, db: Database) -> None:
        p = db.create_project("alpha")
        a1 = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "Story",
            }
        )
        a2 = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://y/2",
                "source_url": "https://y/2",
                "source": "Y",
                "title": "Same Story Different Outlet",
            }
        )
        cluster_id = db.create_cluster(p["id"], a1["id"])
        db.attach_to_cluster(a1["id"], cluster_id)
        db.attach_to_cluster(a2["id"], cluster_id)

        articles = db.list_articles(p["id"], deduped=True)
        ids = {a["id"] for a in articles}
        assert a1["id"] in ids
        assert a2["id"] not in ids

    def test_list_articles_undeduped_returns_all(self, db: Database) -> None:
        p = db.create_project("alpha")
        a1 = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "Story",
            }
        )
        a2 = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://y/2",
                "source_url": "https://y/2",
                "source": "Y",
                "title": "Same Story",
            }
        )
        cluster_id = db.create_cluster(p["id"], a1["id"])
        db.attach_to_cluster(a1["id"], cluster_id)
        db.attach_to_cluster(a2["id"], cluster_id)

        ids = {a["id"] for a in db.list_articles(p["id"], deduped=False)}
        assert a1["id"] in ids and a2["id"] in ids

    def test_list_articles_since(self, db: Database) -> None:
        p = db.create_project("alpha")
        old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        recent = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/old",
                "source_url": "https://x/old",
                "source": "X",
                "title": "Old",
                "fetched_at": old,
            }
        )
        db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/new",
                "source_url": "https://x/new",
                "source": "X",
                "title": "New",
                "fetched_at": recent,
            }
        )
        cutoff = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        titles = [a["title"] for a in db.list_articles(p["id"], since=cutoff)]
        assert "New" in titles
        assert "Old" not in titles

    def test_cluster_members(self, db: Database) -> None:
        p = db.create_project("alpha")
        a = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "A",
            }
        )
        b = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://y/2",
                "source_url": "https://y/2",
                "source": "Y",
                "title": "B",
            }
        )
        cluster_id = db.create_cluster(p["id"], a["id"])
        db.attach_to_cluster(a["id"], cluster_id)
        db.attach_to_cluster(b["id"], cluster_id)
        members = db.article_cluster_members(cluster_id)
        assert {m["title"] for m in members} == {"A", "B"}
