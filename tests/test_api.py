"""End-to-end tests for the FastAPI app.

Rock-solid coverage of every endpoint + every error path + cascading
behavior. Each test asserts a real observed contract, not just status
codes. Mocks are limited to ``metatron.poller.parse_feed`` (RSS fetch)
so the rest of the pipeline — API → DB → poller → dedup → response —
runs against the real implementation with a real SQLite file.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

import pytest
from fastapi.testclient import TestClient

from metatron.api import create_app
from metatron.config import ApiConfig, MetatronConfig
from metatron.db import Database
from metatron.fetcher import FeedFetchError, FetchedItem
from metatron.llm import BatchJudge


# ── shared scaffolding ────────────────────────────────────────────────────


class _NoopJudge(BatchJudge):
    """LLM judge that never invokes the CLI — keeps dedup tests focused on
    the cheap layers (URL canonicalization, normalized title overlap)."""

    @property
    def enabled(self) -> bool:  # type: ignore[override]
        return False

    def cluster(self, items):  # type: ignore[override]
        return []


def _client(tmp_path: Path, *, api_token: str = "") -> tuple[TestClient, Database]:
    db = Database(path=tmp_path / "metatron.db")
    config = MetatronConfig(api=ApiConfig(host="127.0.0.1", port=0, api_token=api_token))
    judge = _NoopJudge()
    app = create_app(config=config, db=db, judge=judge, poller=None)
    return TestClient(app), db


def _fetched(
    title: str,
    url: str,
    *,
    source: str = "Outlet",
    summary: str = "",
    published: datetime | None = None,
    body: str = "",
) -> FetchedItem:
    return FetchedItem(
        title=title,
        source_url=url,
        summary=summary,
        source=source,
        published=published or datetime.now(timezone.utc),
        body=body,
    )


def _make_project(client: TestClient, name: str = "alpha") -> str:
    r = client.post("/projects", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _add_feed(
    client: TestClient,
    project_id: str,
    url: str = "https://feed.example/rss",
    *,
    name: str | None = None,
    category: str = "",
    poll_interval_seconds: int = 1800,
) -> dict:
    payload: dict = {"url": url, "category": category, "poll_interval_seconds": poll_interval_seconds}
    if name is not None:
        payload["name"] = name
    r = client.post(f"/projects/{project_id}/feeds", json=payload)
    assert r.status_code == 201, r.text
    return r.json()


# ── /health ──────────────────────────────────────────────────────────────


class TestHealth:
    def test_returns_ok_and_llm_disabled_for_noop_judge(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body == {"status": "ok", "llm_enabled": False}

    def test_open_even_when_api_token_set(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/health")
        assert r.status_code == 200

    def test_open_with_wrong_auth_header(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/health", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 200


# ── /projects ────────────────────────────────────────────────────────────


class TestProjects:
    def test_create_returns_id_name_created_at(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects", json={"name": "alpha"})
        assert r.status_code == 201
        body = r.json()
        assert set(body) == {"id", "name", "created_at"}
        assert body["name"] == "alpha"
        assert len(body["id"]) >= 12
        # created_at must round-trip as ISO with timezone — Python's
        # fromisoformat handles +00:00 from Python 3.11+.
        parsed = datetime.fromisoformat(body["created_at"])
        assert parsed.tzinfo is not None

    def test_create_empty_name_is_422(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects", json={"name": ""})
        assert r.status_code == 422

    def test_create_oversize_name_is_422(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects", json={"name": "a" * 201})
        assert r.status_code == 422

    def test_create_missing_name_is_422(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects", json={})
        assert r.status_code == 422

    def test_duplicate_name_returns_409_not_500(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        client.post("/projects", json={"name": "alpha"})
        r = client.post("/projects", json={"name": "alpha"})
        assert r.status_code == 409
        assert "alpha" in r.text or "fail" in r.text.lower() or "unique" in r.text.lower()

    def test_list_empty_returns_empty_array(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.get("/projects")
        assert r.status_code == 200
        assert r.json() == []

    def test_list_sorted_by_created_at(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        client.post("/projects", json={"name": "first"})
        client.post("/projects", json={"name": "second"})
        client.post("/projects", json={"name": "third"})
        rows = client.get("/projects").json()
        assert [r["name"] for r in rows] == ["first", "second", "third"]

    def test_delete_returns_204_and_removes(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        r = client.delete(f"/projects/{pid}")
        assert r.status_code == 204
        assert r.content == b""
        assert client.get("/projects").json() == []

    def test_delete_unknown_returns_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.delete("/projects/does-not-exist")
        assert r.status_code == 404
        assert "not found" in r.text.lower()

    def test_delete_cascades_to_feeds_and_articles(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://a/rss")
        _add_feed(client, pid, "https://b/rss")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("hello", "https://a/article-1"),
                _fetched("world", "https://b/article-1"),
            ]
            client.post(f"/projects/{pid}/refresh")

        # Verify state pre-delete: 2 feeds, 2 articles.
        assert len(db.list_feeds(pid)) == 2
        assert len(db.list_articles(pid, limit=10)) == 2

        # Delete the project; the FK cascades should drop everything.
        r = client.delete(f"/projects/{pid}")
        assert r.status_code == 204
        # The DB-level invariant: no orphaned feeds or articles remain.
        with db.connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM feeds").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0] == 0


# ── /projects/{pid}/feeds ────────────────────────────────────────────────


class TestFeeds:
    def test_add_derives_name_from_url_host(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        r = client.post(
            f"/projects/{pid}/feeds",
            json={"url": "https://hnrss.org/frontpage"},
        )
        assert r.status_code == 201
        body = r.json()
        assert body["name"] == "hnrss.org"  # www. stripped, host returned
        # Defaults documented in the API surface.
        assert body["enabled"] is True
        assert body["category"] == ""
        assert body["poll_interval_seconds"] == 1800
        assert body["last_polled"] is None
        assert body["last_error"] is None

    def test_add_strips_www_prefix_for_derived_name(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        r = client.post(
            f"/projects/{pid}/feeds",
            json={"url": "https://www.example.com/feed.xml"},
        )
        assert r.json()["name"] == "example.com"

    def test_add_explicit_name_wins(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        feed = _add_feed(client, pid, "https://a/rss", name="My Custom Name")
        assert feed["name"] == "My Custom Name"

    def test_add_with_category_and_interval(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        feed = _add_feed(
            client, pid, "https://a/rss",
            category="tech",
            poll_interval_seconds=600,
        )
        assert feed["category"] == "tech"
        assert feed["poll_interval_seconds"] == 600

    def test_add_to_unknown_project_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects/nope/feeds", json={"url": "https://x/rss"})
        assert r.status_code == 404

    def test_add_duplicate_url_in_same_project_is_409(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://a/rss")
        r = client.post(f"/projects/{pid}/feeds", json={"url": "https://a/rss"})
        assert r.status_code == 409

    def test_add_same_url_in_different_projects_allowed(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        p1 = _make_project(client, "p1")
        p2 = _make_project(client, "p2")
        _add_feed(client, p1, "https://a/rss")
        feed2 = _add_feed(client, p2, "https://a/rss")
        # Both feeds exist; UNIQUE(project_id, url) scopes correctly.
        assert feed2["project_id"] == p2

    def test_add_empty_url_is_422(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        r = client.post(f"/projects/{pid}/feeds", json={"url": ""})
        assert r.status_code == 422

    def test_add_missing_url_is_422(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        r = client.post(f"/projects/{pid}/feeds", json={"name": "no url"})
        assert r.status_code == 422

    def test_list_scoped_to_project_and_sorted_by_name(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        p1 = _make_project(client, "p1")
        p2 = _make_project(client, "p2")
        _add_feed(client, p1, "https://c/rss", name="Charlie")
        _add_feed(client, p1, "https://a/rss", name="Alpha")
        _add_feed(client, p1, "https://b/rss", name="Bravo")
        _add_feed(client, p2, "https://z/rss", name="Zulu")

        rows = client.get(f"/projects/{p1}/feeds").json()
        assert [f["name"] for f in rows] == ["Alpha", "Bravo", "Charlie"]
        rows2 = client.get(f"/projects/{p2}/feeds").json()
        assert [f["name"] for f in rows2] == ["Zulu"]

    def test_list_unknown_project_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.get("/projects/nope/feeds")
        assert r.status_code == 404

    def test_list_empty_returns_empty_array(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        assert client.get(f"/projects/{pid}/feeds").json() == []

    def test_delete_returns_204_and_removes(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        feed = _add_feed(client, pid)
        r = client.delete(f"/feeds/{feed['id']}")
        assert r.status_code == 204
        assert client.get(f"/projects/{pid}/feeds").json() == []

    def test_delete_unknown_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.delete("/feeds/nonexistent-id")
        assert r.status_code == 404

    def test_delete_then_re_add_same_url_succeeds(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        feed = _add_feed(client, pid, "https://a/rss")
        client.delete(f"/feeds/{feed['id']}")
        # Re-adding the same URL must not 409 — the UNIQUE constraint
        # only applies to rows currently in the table.
        new_feed = _add_feed(client, pid, "https://a/rss")
        assert new_feed["id"] != feed["id"]


# ── /projects/{pid}/articles ─────────────────────────────────────────────


class TestArticles:
    def test_list_empty_returns_empty_array(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        assert client.get(f"/projects/{pid}/articles").json() == []

    def test_list_unknown_project_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.get("/projects/nope/articles")
        assert r.status_code == 404

    def test_list_returns_full_article_shape(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("Title", "https://a/x", source="A", summary="sum"),
            ]
            client.post(f"/projects/{pid}/refresh")
        rows = client.get(f"/projects/{pid}/articles").json()
        assert len(rows) == 1
        row = rows[0]
        assert set(row) == {
            "id", "project_id", "canonical_url", "source_url", "source",
            "title", "summary", "published", "fetched_at", "cluster_id",
            "category",
        }
        assert row["title"] == "Title"
        assert row["summary"] == "sum"
        assert row["source"] == "A"
        assert row["project_id"] == pid

    def test_list_returns_deduped_view_only(self, tmp_path: Path) -> None:
        # Two articles with the same normalized title cluster together.
        # The deduped /articles view exposes the canonical only.
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("Apple announces Vision Pro", "https://a/1", source="A"),
                _fetched("BREAKING: Apple announces Vision Pro", "https://b/2", source="B"),
            ]
            client.post(f"/projects/{pid}/refresh")
        rows = client.get(f"/projects/{pid}/articles").json()
        # Two articles were ingested but only the canonical surfaces.
        assert len(rows) == 1

    def test_limit_clamps_to_500_and_rejects_oversize(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        # ge=1, le=500 — FastAPI validates the query string.
        assert client.get(f"/projects/{pid}/articles?limit=501").status_code == 422
        assert client.get(f"/projects/{pid}/articles?limit=0").status_code == 422
        assert client.get(f"/projects/{pid}/articles?limit=-1").status_code == 422
        # Boundary values accepted.
        assert client.get(f"/projects/{pid}/articles?limit=1").status_code == 200
        assert client.get(f"/projects/{pid}/articles?limit=500").status_code == 200

    def test_limit_default_is_50(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched(f"Title {i}", f"https://a/{i}") for i in range(75)
            ]
            client.post(f"/projects/{pid}/refresh")
        # No limit param → uses default of 50.
        rows = client.get(f"/projects/{pid}/articles").json()
        assert len(rows) == 50

    def test_limit_honors_explicit_value(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched(f"Title {i}", f"https://a/{i}") for i in range(20)
            ]
            client.post(f"/projects/{pid}/refresh")
        rows = client.get(f"/projects/{pid}/articles?limit=10").json()
        assert len(rows) == 10

    def test_since_filter_excludes_articles_before_cutoff(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        # Ingest one article.
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("Old", "https://a/old")]
            client.post(f"/projects/{pid}/refresh")
        # Capture a timestamp strictly after that ingest.
        between = datetime.now(timezone.utc).isoformat()
        # Ingest a second article after `between`.
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("New", "https://a/new")]
            client.post(f"/projects/{pid}/refresh")

        rows = client.get(f"/projects/{pid}/articles?since={between}").json()
        titles = [r["title"] for r in rows]
        assert "New" in titles
        assert "Old" not in titles

    def test_since_future_returns_empty(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("x", "https://a/x")]
            client.post(f"/projects/{pid}/refresh")
        far_future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        assert client.get(f"/projects/{pid}/articles?since={far_future}").json() == []

    def test_since_past_returns_all(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("a", "https://a/1"),
                _fetched("b", "https://a/2"),
            ]
            client.post(f"/projects/{pid}/refresh")
        far_past = "1970-01-01T00:00:00+00:00"
        rows = client.get(f"/projects/{pid}/articles?since={far_past}").json()
        assert len(rows) == 2

    def test_since_inclusive_boundary(self, tmp_path: Path) -> None:
        # The DAL uses fetched_at >= since (inclusive). An article at
        # exactly the cutoff timestamp is included.
        client, db = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("x", "https://a/x")]
            client.post(f"/projects/{pid}/refresh")
        # Read the article's exact fetched_at and use it as `since`.
        articles = client.get(f"/projects/{pid}/articles").json()
        cutoff = articles[0]["fetched_at"]
        rows = client.get(f"/projects/{pid}/articles?since={cutoff}").json()
        assert len(rows) == 1


# ── /articles/{id} ───────────────────────────────────────────────────────


class TestArticleDetail:
    def test_detail_includes_body_and_empty_cluster_members(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("Title", "https://a/x", summary="sum", body="article body"),
            ]
            client.post(f"/projects/{pid}/refresh")
        aid = client.get(f"/projects/{pid}/articles").json()[0]["id"]

        r = client.get(f"/articles/{aid}")
        assert r.status_code == 200
        body = r.json()
        assert body["id"] == aid
        assert body["body"] == "article body"
        # Singleton article has no cluster_id, so cluster_members is empty.
        assert body["cluster_id"] is None
        assert body["cluster_members"] == []

    def test_detail_returns_cluster_members_when_clustered(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                _fetched("Apple announces Vision Pro", "https://a/1", source="A"),
                _fetched("BREAKING: Apple announces Vision Pro", "https://b/2", source="B"),
            ]
            client.post(f"/projects/{pid}/refresh")
        canonical = client.get(f"/projects/{pid}/articles").json()[0]
        r = client.get(f"/articles/{canonical['id']}")
        body = r.json()
        assert body["cluster_id"] is not None
        # Two articles in the cluster — the canonical + the sibling.
        members = body["cluster_members"]
        assert len(members) == 2
        # Member shape is documented as id/source/title/source_url.
        for m in members:
            assert set(m) == {"id", "source", "title", "source_url"}

    def test_detail_unknown_id_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.get("/articles/nope")
        assert r.status_code == 404


# ── /projects/{pid}/refresh ──────────────────────────────────────────────


class TestRefresh:
    def test_returns_full_pollstats_shape(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("x", "https://a/x")]
            r = client.post(f"/projects/{pid}/refresh")
        assert r.status_code == 200
        stats = r.json()
        assert set(stats) == {
            "polled", "new_articles", "duplicates", "cluster_joins", "feed_errors",
        }
        assert stats["polled"] == 1
        assert stats["new_articles"] == 1
        assert stats["duplicates"] == 0
        assert stats["feed_errors"] == 0

    def test_unknown_project_is_404(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects/nope/refresh")
        assert r.status_code == 404

    def test_second_refresh_marks_repeats_as_duplicates(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid)
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("x", "https://a/x")]
            client.post(f"/projects/{pid}/refresh")
            mock_parse.return_value = [_fetched("x", "https://a/x")]
            r = client.post(f"/projects/{pid}/refresh")
        stats = r.json()
        assert stats["new_articles"] == 0
        assert stats["duplicates"] == 1

    def test_partial_failure_some_feeds_succeed(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = _make_project(client)
        good = _add_feed(client, pid, "https://good/rss")
        bad = _add_feed(client, pid, "https://bad/rss")

        def parse_side_effect(url: str, **_kw):
            if "bad" in url:
                raise FeedFetchError("network unreachable")
            return [_fetched("hello", "https://good/article-1")]

        with patch("metatron.poller.parse_feed", side_effect=parse_side_effect):
            r = client.post(f"/projects/{pid}/refresh")
        stats = r.json()
        assert stats["feed_errors"] == 1
        assert stats["new_articles"] == 1
        # Bad feed's last_error is persisted; good feed's is None.
        bad_row = db.get_feed(bad["id"])
        good_row = db.get_feed(good["id"])
        assert bad_row is not None and good_row is not None
        assert "network unreachable" in (bad_row["last_error"] or "")
        assert good_row["last_error"] is None

    def test_successful_refresh_clears_prior_error(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = _make_project(client)
        feed = _add_feed(client, pid)
        with patch("metatron.poller.parse_feed", side_effect=FeedFetchError("boom")):
            client.post(f"/projects/{pid}/refresh")
        row = db.get_feed(feed["id"])
        assert row is not None
        assert "boom" in (row["last_error"] or "")
        # Now a clean parse — last_error should be cleared.
        with patch("metatron.poller.parse_feed", return_value=[]):
            client.post(f"/projects/{pid}/refresh")
        row = db.get_feed(feed["id"])
        assert row is not None
        assert row["last_error"] is None


# ── auth: bearer token gating ────────────────────────────────────────────


class TestAuth:
    """All authenticated endpoints exercised against the same token policy.

    Every endpoint that depends on ``require_auth`` should:
      * 401 when no token
      * 401 when wrong token
      * 401 when malformed Authorization header
      * succeed when correct token
    """

    @pytest.fixture()
    def authed(self, tmp_path: Path) -> tuple[TestClient, Database]:
        return _client(tmp_path, api_token="secret")

    def test_no_token_rejected(self, authed: tuple[TestClient, Database]) -> None:
        client, _ = authed
        r = client.get("/projects")
        assert r.status_code == 401
        assert "Missing bearer token" in r.text

    def test_wrong_token_rejected(self, authed: tuple[TestClient, Database]) -> None:
        client, _ = authed
        r = client.get("/projects", headers={"Authorization": "Bearer nope"})
        assert r.status_code == 401
        assert "Invalid bearer token" in r.text

    def test_malformed_authorization_header_rejected(
        self, authed: tuple[TestClient, Database]
    ) -> None:
        client, _ = authed
        # No "Bearer " prefix.
        r1 = client.get("/projects", headers={"Authorization": "secret"})
        assert r1.status_code == 401
        # Wrong scheme.
        r2 = client.get("/projects", headers={"Authorization": "Basic secret"})
        assert r2.status_code == 401
        # Empty value.
        r3 = client.get("/projects", headers={"Authorization": ""})
        assert r3.status_code == 401

    def test_correct_token_allows_every_authenticated_endpoint(
        self, authed: tuple[TestClient, Database]
    ) -> None:
        client, _ = authed
        h = {"Authorization": "Bearer secret"}

        # POST /projects
        r = client.post("/projects", json={"name": "p"}, headers=h)
        assert r.status_code == 201
        pid = r.json()["id"]

        # GET /projects
        assert client.get("/projects", headers=h).status_code == 200

        # POST /projects/{pid}/feeds
        r = client.post(
            f"/projects/{pid}/feeds", json={"url": "https://a/rss"}, headers=h,
        )
        assert r.status_code == 201
        fid = r.json()["id"]

        # GET /projects/{pid}/feeds
        assert client.get(f"/projects/{pid}/feeds", headers=h).status_code == 200

        # POST /projects/{pid}/refresh
        with patch("metatron.poller.parse_feed", return_value=[]):
            assert client.post(f"/projects/{pid}/refresh", headers=h).status_code == 200

        # GET /projects/{pid}/articles
        assert client.get(f"/projects/{pid}/articles", headers=h).status_code == 200

        # DELETE /feeds/{fid}
        assert client.delete(f"/feeds/{fid}", headers=h).status_code == 204

        # DELETE /projects/{pid}
        assert client.delete(f"/projects/{pid}", headers=h).status_code == 204

    def test_unauthenticated_user_cannot_create_or_list_feeds(
        self, authed: tuple[TestClient, Database]
    ) -> None:
        client, db = authed
        # Use the DB directly to seed since the API is gated.
        proj = db.create_project("p")
        pid = proj["id"]
        assert client.get(f"/projects/{pid}/feeds").status_code == 401
        assert client.post(
            f"/projects/{pid}/feeds", json={"url": "https://a/rss"},
        ).status_code == 401


# ── concurrency: two refreshes for the same project ─────────────────────


class TestConcurrency:
    def test_concurrent_refreshes_do_not_duplicate_articles(
        self, tmp_path: Path
    ) -> None:
        """The DAL's ON CONFLICT DO NOTHING on (project_id, canonical_url)
        is the load-bearing race protection. Fire two refreshes in
        parallel and assert each item lands exactly once."""
        client, db = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://a/rss")
        _add_feed(client, pid, "https://b/rss")

        items_by_feed = {
            "https://a/rss": [_fetched("alpha", "https://a/article-1")],
            "https://b/rss": [_fetched("bravo", "https://b/article-1")],
        }

        def parse_side_effect(url: str, **_kw):
            return items_by_feed[url]

        results: list[dict] = []
        errors: list[Exception] = []

        def hit_refresh() -> None:
            try:
                r = client.post(f"/projects/{pid}/refresh")
                results.append(r.json())
            except Exception as e:  # pragma: no cover - surfaced via errors list
                errors.append(e)

        with patch("metatron.poller.parse_feed", side_effect=parse_side_effect):
            t1 = threading.Thread(target=hit_refresh)
            t2 = threading.Thread(target=hit_refresh)
            t1.start(); t2.start()
            t1.join(); t2.join()

        assert errors == []
        assert len(results) == 2

        # Across both refreshes, every distinct article exists exactly once.
        articles = db.list_articles(pid, limit=100)
        urls = sorted(a["canonical_url"] for a in articles)
        assert urls == sorted(["https://a/article-1", "https://b/article-1"])

        # And the two stats objects together must account for two distinct
        # outcomes: 2 new_articles total, the rest as duplicates.
        total_new = sum(r["new_articles"] for r in results)
        total_dup = sum(r["duplicates"] for r in results)
        assert total_new + total_dup == 4  # 2 feeds × 2 refreshes = 4 fetch attempts
        assert total_new == 2


# ── OpenAPI surface ──────────────────────────────────────────────────────


class TestOpenAPI:
    EXPECTED_PATHS = {
        "/health",
        "/projects",
        "/projects/{project_id}",
        "/projects/{project_id}/feeds",
        "/projects/{project_id}/articles",
        "/projects/{project_id}/refresh",
        "/feeds/{feed_id}",
        "/articles/{article_id}",
        "/projects/{project_id}/articles/{article_id}",
    }

    def test_openapi_spec_lists_every_documented_endpoint(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        spec = client.get("/openapi.json").json()
        assert set(spec["paths"].keys()) == self.EXPECTED_PATHS

    def test_openapi_spec_open_even_when_api_is_gated(self, tmp_path: Path) -> None:
        # Useful contract: clients can discover endpoints without auth.
        # (If you ever want the spec gated, this test will surface it.)
        client, _ = _client(tmp_path, api_token="secret")
        assert client.get("/openapi.json").status_code == 200

    def test_articles_endpoint_advertises_query_constraints(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        spec = client.get("/openapi.json").json()
        params = spec["paths"]["/projects/{project_id}/articles"]["get"]["parameters"]
        by_name = {p["name"]: p for p in params}
        assert "since" in by_name
        assert "limit" in by_name
        assert by_name["limit"]["schema"]["minimum"] == 1
        assert by_name["limit"]["schema"]["maximum"] == 500


class TestArticleCategoryFilter:
    def test_article_carries_feed_category(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://w/rss", name="W", category="writing")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("Essay", "https://w/1", source="W")]
            client.post(f"/projects/{pid}/refresh")
        rows = client.get(f"/projects/{pid}/articles").json()
        assert rows[0]["category"] == "writing"

    def test_filter_by_category_param(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://w/rss", name="W", category="writing")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("Essay", "https://w/1", source="W")]
            client.post(f"/projects/{pid}/refresh")
        assert len(client.get(f"/projects/{pid}/articles?category=writing").json()) == 1
        assert client.get(f"/projects/{pid}/articles?category=news").json() == []
        # No category param is the existing behavior: everything.
        assert len(client.get(f"/projects/{pid}/articles").json()) == 1

    def test_filter_accepts_multiple_categories(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = _make_project(client)
        # Insert directly so we control categories without polling many feeds.
        for n, cat in [(1, "writing"), (2, "news"), (3, "ideas")]:
            db.insert_article(
                {
                    "project_id": pid,
                    "canonical_url": f"https://x/{n}",
                    "source_url": f"https://x/{n}",
                    "source": "X",
                    "title": f"T{n}",
                    "category": cat,
                }
            )
        titles = {
            r["title"]
            for r in client.get(f"/projects/{pid}/articles?category=writing,ideas").json()
        }
        assert titles == {"T1", "T3"}


class TestArticleDetailAndProjectScopedRoute:
    def _seed_one(self, tmp_path):
        client, db = _client(tmp_path)
        pid = _make_project(client)
        _add_feed(client, pid, "https://w/rss", name="W", category="writing")
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [_fetched("Essay", "https://w/1", source="W")]
            client.post(f"/projects/{pid}/refresh")
        aid = client.get(f"/projects/{pid}/articles").json()[0]["id"]
        return client, pid, aid

    def test_bare_detail_includes_category(self, tmp_path: Path) -> None:
        client, pid, aid = self._seed_one(tmp_path)
        d = client.get(f"/articles/{aid}").json()
        assert d["category"] == "writing"
        assert "body" in d and "cluster_members" in d

    def test_project_scoped_detail_ok(self, tmp_path: Path) -> None:
        client, pid, aid = self._seed_one(tmp_path)
        r = client.get(f"/projects/{pid}/articles/{aid}")
        assert r.status_code == 200
        assert r.json()["category"] == "writing"

    def test_project_scoped_detail_wrong_project_is_404(self, tmp_path: Path) -> None:
        client, pid, aid = self._seed_one(tmp_path)
        other = _make_project(client, name="other")
        r = client.get(f"/projects/{other}/articles/{aid}")
        assert r.status_code == 404

    def test_project_scoped_detail_unknown_article_is_404(self, tmp_path: Path) -> None:
        client, pid, aid = self._seed_one(tmp_path)
        assert client.get(f"/projects/{pid}/articles/does-not-exist").status_code == 404
