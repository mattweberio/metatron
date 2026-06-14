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


class TestArticleCategories:
    def test_insert_article_stores_category(self, db: Database) -> None:
        p = db.create_project("alpha")
        art = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "Hello",
                "category": "writing",
            }
        )
        assert db.get_article(art["id"])["category"] == "writing"

    def test_insert_article_defaults_category_to_empty(self, db: Database) -> None:
        p = db.create_project("alpha")
        art = db.insert_article(
            {
                "project_id": p["id"],
                "canonical_url": "https://x/1",
                "source_url": "https://x/1",
                "source": "X",
                "title": "Hello",
            }
        )
        assert db.get_article(art["id"])["category"] == ""

    def _seed(self, db: Database, project_id: str, n: int, source: str, category: str) -> None:
        db.insert_article(
            {
                "project_id": project_id,
                "canonical_url": f"https://x/{n}",
                "source_url": f"https://x/{n}",
                "source": source,
                "title": f"T{n}",
                "category": category,
            }
        )

    def test_list_articles_filter_by_single_category(self, db: Database) -> None:
        p = db.create_project("alpha")
        self._seed(db, p["id"], 1, "X", "writing")
        self._seed(db, p["id"], 2, "Y", "news")
        rows = db.list_articles(p["id"], categories="writing")
        assert [r["title"] for r in rows] == ["T1"]

    def test_list_articles_filter_by_multiple_categories(self, db: Database) -> None:
        p = db.create_project("alpha")
        self._seed(db, p["id"], 1, "X", "writing")
        self._seed(db, p["id"], 2, "Y", "news")
        self._seed(db, p["id"], 3, "Z", "ideas")
        titles = {r["title"] for r in db.list_articles(p["id"], categories="writing,ideas")}
        assert titles == {"T1", "T3"}

    def test_list_articles_no_category_returns_all(self, db: Database) -> None:
        p = db.create_project("alpha")
        self._seed(db, p["id"], 1, "X", "writing")
        self._seed(db, p["id"], 2, "Y", "news")
        assert len(db.list_articles(p["id"])) == 2

    def test_list_articles_blank_category_is_ignored(self, db: Database) -> None:
        p = db.create_project("alpha")
        self._seed(db, p["id"], 1, "X", "writing")
        self._seed(db, p["id"], 2, "Y", "news")
        # An empty/whitespace category string must not filter anything out.
        assert len(db.list_articles(p["id"], categories="")) == 2
        assert len(db.list_articles(p["id"], categories="  ,  ")) == 2

    def test_backfill_article_categories_from_feed(self, db: Database) -> None:
        p = db.create_project("alpha")
        # Feeds carry the category; pre-existing articles do not.
        db.add_feed(p["id"], "https://x/rss", "X", category="writing")
        db.add_feed(p["id"], "https://y/rss", "Y", category="news")
        self._seed(db, p["id"], 1, "X", "")  # legacy article, no category
        self._seed(db, p["id"], 2, "Y", "")
        self._seed(db, p["id"], 3, "Unknown", "")  # no matching feed
        updated = db.backfill_article_categories(p["id"])
        assert updated == 2
        cats = {r["title"]: r["category"] for r in db.list_articles(p["id"])}
        assert cats["T1"] == "writing"
        assert cats["T2"] == "news"
        assert cats["T3"] == ""  # unmatched stays empty

    def test_migration_adds_category_to_legacy_db(self, tmp_path) -> None:
        # Simulate a pre-category articles table, then open it with Database()
        # and confirm the guarded migration adds the column without data loss.
        path = tmp_path / "legacy.db"
        conn = sqlite3.connect(path)
        conn.executescript(
            """
            CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
            CREATE TABLE articles (
                id TEXT PRIMARY KEY, project_id TEXT NOT NULL, canonical_url TEXT NOT NULL,
                source_url TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '',
                published TEXT, fetched_at TEXT NOT NULL, cluster_id TEXT,
                UNIQUE(project_id, canonical_url)
            );
            INSERT INTO projects VALUES ('p1', 'alpha', '2026-01-01T00:00:00+00:00');
            INSERT INTO articles (id, project_id, canonical_url, source_url, source, title, fetched_at)
                VALUES ('a1', 'p1', 'https://x/1', 'https://x/1', 'X', 'Legacy', '2026-01-01T00:00:00+00:00');
            """
        )
        conn.commit()
        conn.close()

        db = Database(path=path)
        cols = {r["title"]: r["category"] for r in db.list_articles("p1")}
        assert cols == {"Legacy": ""}  # column exists, default empty, row intact


class TestCategoryClusterAware:
    def _art(self, db, pid, n, source, cat):
        return db.insert_article({
            "project_id": pid, "canonical_url": f"https://x/{n}", "source_url": f"https://x/{n}",
            "source": source, "title": f"T{n}", "category": cat,
        })

    def test_cross_category_cluster_surfaces_under_member_category(self, db: Database) -> None:
        # Canonical is 'news'; a clustered member is 'writing'. Filtering by
        # 'writing' must still surface the canonical (the story is writing-sourced).
        p = db.create_project("alpha")
        canon = self._art(db, p["id"], 1, "News Co", "news")
        member = self._art(db, p["id"], 2, "Essayist", "writing")
        cid = db.create_cluster(p["id"], canon["id"])
        db.attach_to_cluster(canon["id"], cid)
        db.attach_to_cluster(member["id"], cid)

        ids = {a["id"] for a in db.list_articles(p["id"], categories="writing")}
        assert canon["id"] in ids          # surfaces via the writing member
        assert member["id"] not in ids      # non-canonical stays hidden (deduped)
        # And it still surfaces under the canonical's own category.
        assert canon["id"] in {a["id"] for a in db.list_articles(p["id"], categories="news")}
        # A category present nowhere in the cluster returns nothing.
        assert db.list_articles(p["id"], categories="dev") == []

    def test_singleton_uses_its_own_category_only(self, db: Database) -> None:
        p = db.create_project("alpha")
        self._art(db, p["id"], 1, "S", "writing")  # no cluster
        assert len(db.list_articles(p["id"], categories="writing")) == 1
        assert db.list_articles(p["id"], categories="news") == []


class TestCategoryCombosAndMigration:
    def test_since_and_category_combine(self, db: Database) -> None:
        p = db.create_project("alpha")
        old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        new = datetime.now(timezone.utc).isoformat()
        db.insert_article({"project_id": p["id"], "canonical_url": "https://x/1", "source_url": "https://x/1",
                           "source": "X", "title": "old-writing", "category": "writing", "fetched_at": old})
        db.insert_article({"project_id": p["id"], "canonical_url": "https://x/2", "source_url": "https://x/2",
                           "source": "Y", "title": "new-writing", "category": "writing", "fetched_at": new})
        cutoff = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        titles = [a["title"] for a in db.list_articles(p["id"], since=cutoff, categories="writing")]
        assert titles == ["new-writing"]

    def test_filter_excludes_blank_category_legacy_rows(self, db: Database) -> None:
        p = db.create_project("alpha")
        db.insert_article({"project_id": p["id"], "canonical_url": "https://x/1", "source_url": "https://x/1",
                           "source": "X", "title": "legacy", "category": ""})
        assert db.list_articles(p["id"], categories="writing") == []
        assert len(db.list_articles(p["id"])) == 1  # unfiltered still sees it

    def test_backfill_deterministic_on_duplicate_feed_names(self, db: Database) -> None:
        # Two feeds share a name with different categories — backfill must be
        # deterministic (ORDER BY category), not insertion-order dependent.
        p = db.create_project("alpha")
        db.add_feed(p["id"], "https://a/rss", "Dup", category="writing")
        db.add_feed(p["id"], "https://b/rss", "Dup", category="news")
        db.insert_article({"project_id": p["id"], "canonical_url": "https://x/1", "source_url": "https://x/1",
                           "source": "Dup", "title": "T1", "category": ""})
        db.backfill_article_categories(p["id"])
        # ORDER BY f.category -> 'news' sorts before 'writing'
        assert db.list_articles(p["id"])[0]["category"] == "news"

    def test_migration_preserves_rows_creates_index_and_is_idempotent(self, tmp_path) -> None:
        path = tmp_path / "legacy.db"
        conn = sqlite3.connect(path)
        conn.executescript(
            """
            CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
            CREATE TABLE articles (
                id TEXT PRIMARY KEY, project_id TEXT NOT NULL, canonical_url TEXT NOT NULL,
                source_url TEXT NOT NULL, source TEXT NOT NULL, title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '', body TEXT NOT NULL DEFAULT '',
                published TEXT, fetched_at TEXT NOT NULL, cluster_id TEXT,
                UNIQUE(project_id, canonical_url)
            );
            INSERT INTO projects VALUES ('p1', 'alpha', '2026-01-01T00:00:00+00:00');
            INSERT INTO articles (id, project_id, canonical_url, source_url, source, title, fetched_at)
                VALUES ('a1','p1','https://x/1','https://x/1','X','One','2026-01-01T00:00:00+00:00'),
                       ('a2','p1','https://x/2','https://x/2','Y','Two','2026-01-02T00:00:00+00:00');
            """
        )
        conn.commit(); conn.close()

        Database(path=path)            # first open migrates
        db2 = Database(path=path)      # second open must be a no-op (idempotent)
        rows = {r["title"]: r["category"] for r in db2.list_articles("p1")}
        assert rows == {"One": "", "Two": ""}      # both rows preserved, default ''
        with db2.connect() as conn:
            idx = {r[1] for r in conn.execute("PRAGMA index_list(articles)")}
            assert "idx_articles_category" in idx
