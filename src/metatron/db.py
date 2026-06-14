"""SQLite schema and helpers for Metatron.

Single-file database at ~/.local/share/metatron/metatron.db (XDG-state by
default; override with [database].path in config.toml).

Schema:
  projects(id, name, created_at)
  feeds(id, project_id, url, name, category, enabled, poll_interval_seconds, last_polled, last_error)
  articles(id, project_id, canonical_url, source_url, source, title, summary, body, published, fetched_at, cluster_id, category)
  clusters(id, project_id, canonical_article_id, created_at)

A "cluster" is a deduplicated group of articles all covering the same story
across outlets. The canonical_article_id points at the first article in the
cluster (the one we keep showing). Members of a cluster have cluster_id set
to that cluster's id.
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def default_db_path() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME") or os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "metatron" / "metatron.db"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feeds (
    id                    TEXT PRIMARY KEY,
    project_id            TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    url                   TEXT NOT NULL,
    name                  TEXT NOT NULL,
    category              TEXT NOT NULL DEFAULT '',
    enabled               INTEGER NOT NULL DEFAULT 1,
    poll_interval_seconds INTEGER NOT NULL DEFAULT 1800,
    last_polled           TEXT,
    last_error            TEXT,
    UNIQUE(project_id, url)
);

CREATE TABLE IF NOT EXISTS clusters (
    id                    TEXT PRIMARY KEY,
    project_id            TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    canonical_article_id  TEXT NOT NULL,
    created_at            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS articles (
    id             TEXT PRIMARY KEY,
    project_id     TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    canonical_url  TEXT NOT NULL,
    source_url     TEXT NOT NULL,
    source         TEXT NOT NULL,
    title          TEXT NOT NULL,
    summary        TEXT NOT NULL DEFAULT '',
    body           TEXT NOT NULL DEFAULT '',
    published      TEXT,
    fetched_at     TEXT NOT NULL,
    cluster_id     TEXT REFERENCES clusters(id) ON DELETE SET NULL,
    category       TEXT NOT NULL DEFAULT '',
    UNIQUE(project_id, canonical_url)
);

CREATE INDEX IF NOT EXISTS idx_articles_project_fetched ON articles(project_id, fetched_at);
CREATE INDEX IF NOT EXISTS idx_articles_cluster        ON articles(cluster_id);
CREATE INDEX IF NOT EXISTS idx_feeds_project_enabled   ON feeds(project_id, enabled);
"""


class Database:
    """Thin wrapper around sqlite3 with thread-local connections.

    SQLite handles concurrent reads fine. Writes happen from the API thread
    and the poller thread; we use SQLite's WAL mode and a brief busy timeout
    to handle contention.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self.connect() as conn:
            conn.executescript(_SCHEMA)
            self._migrate(conn)
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Idempotent, version-less migrations for databases created before a
        column existed. ``CREATE TABLE IF NOT EXISTS`` cannot add columns to an
        existing table, so we guard each ALTER with a PRAGMA check."""
        cols = {row[1] for row in conn.execute("PRAGMA table_info(articles)")}
        if "category" not in cols:
            conn.execute(
                "ALTER TABLE articles ADD COLUMN category TEXT NOT NULL DEFAULT ''"
            )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_articles_category "
            "ON articles(project_id, category)"
        )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ── projects ─────────────────────────────────────────────────────────
    def create_project(self, name: str) -> dict[str, Any]:
        pid = _new_id()
        now = _now_iso()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO projects (id, name, created_at) VALUES (?, ?, ?)",
                (pid, name, now),
            )
        return {"id": pid, "name": name, "created_at": now}

    def list_projects(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at FROM projects ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, name, created_at FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
        return dict(row) if row else None

    def delete_project(self, project_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
        return cur.rowcount > 0

    # ── feeds ────────────────────────────────────────────────────────────
    def add_feed(
        self,
        project_id: str,
        url: str,
        name: str,
        category: str = "",
        poll_interval_seconds: int = 1800,
    ) -> dict[str, Any]:
        fid = _new_id()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO feeds
                (id, project_id, url, name, category, enabled, poll_interval_seconds)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (fid, project_id, url, name, category, poll_interval_seconds),
            )
        return self.get_feed(fid)  # type: ignore[return-value]

    def get_feed(self, feed_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM feeds WHERE id = ?", (feed_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_feeds(self, project_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feeds WHERE project_id = ? ORDER BY name",
                (project_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_due_feeds(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Feeds whose last_polled + poll_interval_seconds is in the past."""
        now = now or datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM feeds
                 WHERE enabled = 1
                   AND (last_polled IS NULL
                        OR datetime(last_polled, '+' || poll_interval_seconds || ' seconds')
                           <= datetime(?))
                """,
                (now_iso,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_feed(self, feed_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM feeds WHERE id = ?", (feed_id,))
        return cur.rowcount > 0

    def mark_feed_polled(
        self, feed_id: str, error: str | None = None
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE feeds SET last_polled = ?, last_error = ? WHERE id = ?",
                (_now_iso(), error, feed_id),
            )

    # ── articles + clusters ──────────────────────────────────────────────
    def get_article_by_canonical_url(
        self, project_id: str, canonical_url: str
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM articles WHERE project_id = ? AND canonical_url = ?",
                (project_id, canonical_url),
            ).fetchone()
        return dict(row) if row else None

    def recent_articles_for_dedup(
        self, project_id: str, days: int = 7
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, summary, body, canonical_url, cluster_id
                  FROM articles
                 WHERE project_id = ?
                   AND fetched_at >= datetime('now', ?)
                """,
                (project_id, f"-{days} days"),
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_article(self, article: dict[str, Any]) -> dict[str, Any] | None:
        """Insert one article. Returns the inserted row, or ``None`` if a
        row with this ``(project_id, canonical_url)`` already exists. The
        race-safe behavior is important: both the background poller and
        an on-demand /refresh may attempt to insert the same item.
        """
        aid = article.get("id") or _new_id()
        article["id"] = aid
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO articles
                (id, project_id, canonical_url, source_url, source, title,
                 summary, body, published, fetched_at, cluster_id, category)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, canonical_url) DO NOTHING
                """,
                (
                    aid,
                    article["project_id"],
                    article["canonical_url"],
                    article["source_url"],
                    article["source"],
                    article["title"],
                    article.get("summary", ""),
                    article.get("body", ""),
                    article.get("published"),
                    article.get("fetched_at") or _now_iso(),
                    article.get("cluster_id"),
                    article.get("category", ""),
                ),
            )
            if cur.rowcount == 0:
                return None
        return self.get_article(aid)

    def get_article(self, article_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM articles WHERE id = ?", (article_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_articles(
        self,
        project_id: str,
        since: str | None = None,
        categories: str | None = None,
        limit: int = 100,
        deduped: bool = True,
    ) -> list[dict[str, Any]]:
        """List articles for a project, newest first.

        When ``deduped`` is True (default), returns only the canonical
        article from each cluster (or articles with no cluster, which means
        they are themselves canonical).
        """
        params: list[Any] = [project_id]
        where = "WHERE a.project_id = ?"
        if since:
            where += " AND a.fetched_at >= ?"
            params.append(since)
        if categories:
            cats = [c.strip() for c in categories.split(",") if c.strip()]
            if cats:
                placeholders = ",".join("?" * len(cats))
                # Cluster-aware: category is a property of the source feed,
                # but a deduped cluster can span feeds of different
                # categories and only the canonical row surfaces. Show the
                # canonical if ITS category matches OR any member of its
                # cluster matches — so filtering on "writing" never silently
                # drops a writing-sourced story that clustered under another
                # category's canonical.
                where += (
                    f" AND (a.category IN ({placeholders})"
                    " OR (a.cluster_id IS NOT NULL AND EXISTS ("
                    "  SELECT 1 FROM articles m"
                    "   WHERE m.cluster_id = a.cluster_id"
                    f"   AND m.category IN ({placeholders}))))"
                )
                params.extend(cats)
                params.extend(cats)
        if deduped:
            # Either no cluster (singleton — itself canonical) OR the row IS
            # the canonical of its cluster.
            where += (
                " AND (a.cluster_id IS NULL OR a.id = ("
                "  SELECT canonical_article_id FROM clusters WHERE id = a.cluster_id"
                "))"
            )
        params.append(limit)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.* FROM articles a
                 {where}
                 ORDER BY datetime(COALESCE(a.published, a.fetched_at)) DESC
                 LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def backfill_article_categories(self, project_id: str) -> int:
        """One-time: stamp existing articles with their source feed's category.

        Articles carry no feed_id, but the poller sets ``source`` to the feed's
        ``name``, so we join on (project_id, source = feeds.name). Only fills
        rows whose category is still blank; unmatched rows are left empty.
        Returns the number of rows updated.
        """
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE articles
                   SET category = (
                       SELECT f.category FROM feeds f
                        WHERE f.project_id = articles.project_id
                          AND f.name = articles.source
                          AND f.category != ''
                        ORDER BY f.category
                        LIMIT 1
                   )
                 WHERE project_id = ?
                   AND category = ''
                   AND EXISTS (
                       SELECT 1 FROM feeds f
                        WHERE f.project_id = articles.project_id
                          AND f.name = articles.source
                          AND f.category != ''
                   )
                """,
                (project_id,),
            )
            return cur.rowcount

    def create_cluster(
        self, project_id: str, canonical_article_id: str
    ) -> str:
        cid = _new_id()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO clusters (id, project_id, canonical_article_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (cid, project_id, canonical_article_id, _now_iso()),
            )
        return cid

    def attach_to_cluster(self, article_id: str, cluster_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE articles SET cluster_id = ? WHERE id = ?",
                (cluster_id, article_id),
            )

    def article_cluster_members(self, cluster_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source, title, source_url
                  FROM articles
                 WHERE cluster_id = ?
                 ORDER BY fetched_at
                """,
                (cluster_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def _new_id() -> str:
    return secrets.token_urlsafe(12)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
