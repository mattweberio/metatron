"""End-to-end-ish tests for the FastAPI app."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from metatron.api import create_app
from metatron.config import ApiConfig, MetatronConfig
from metatron.db import Database
from metatron.fetcher import FetchedItem
from metatron.llm import BatchJudge


class _NoopJudge(BatchJudge):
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


class TestProjects:
    def test_create_list_delete(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        r = client.post("/projects", json={"name": "alpha"})
        assert r.status_code == 201
        pid = r.json()["id"]

        r = client.get("/projects")
        assert r.status_code == 200
        assert any(p["name"] == "alpha" for p in r.json())

        r = client.delete(f"/projects/{pid}")
        assert r.status_code == 204

    def test_duplicate_name_conflicts(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        client.post("/projects", json={"name": "alpha"})
        r = client.post("/projects", json={"name": "alpha"})
        assert r.status_code == 409


class TestFeeds:
    def test_add_and_list(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = client.post("/projects", json={"name": "alpha"}).json()["id"]
        r = client.post(
            f"/projects/{pid}/feeds",
            json={"url": "https://hnrss.org/frontpage", "category": "tech"},
        )
        assert r.status_code == 201
        assert r.json()["name"] == "hnrss.org"  # derived from URL host
        feeds = client.get(f"/projects/{pid}/feeds").json()
        assert len(feeds) == 1

    def test_delete(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path)
        pid = client.post("/projects", json={"name": "alpha"}).json()["id"]
        feed = client.post(f"/projects/{pid}/feeds", json={"url": "https://a/rss"}).json()
        r = client.delete(f"/feeds/{feed['id']}")
        assert r.status_code == 204
        assert client.get(f"/projects/{pid}/feeds").json() == []


class TestArticles:
    def test_list_and_detail(self, tmp_path: Path) -> None:
        client, db = _client(tmp_path)
        pid = client.post("/projects", json={"name": "alpha"}).json()["id"]
        feed = client.post(f"/projects/{pid}/feeds", json={"url": "https://a/rss"}).json()
        with patch("metatron.poller.parse_feed") as mock_parse:
            mock_parse.return_value = [
                FetchedItem(
                    title="Apple announces something",
                    source_url="https://a/article-1",
                    summary="Apple did a thing",
                    source="A",
                    published=datetime.now(timezone.utc),
                )
            ]
            r = client.post(f"/projects/{pid}/refresh")
        assert r.status_code == 200
        stats = r.json()
        assert stats["polled"] == 1
        assert stats["new_articles"] == 1

        articles = client.get(f"/projects/{pid}/articles").json()
        assert len(articles) == 1
        aid = articles[0]["id"]

        detail = client.get(f"/articles/{aid}").json()
        assert detail["id"] == aid
        assert "body" in detail
        assert "cluster_members" in detail


class TestAuth:
    def test_token_required_when_set(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/projects")
        assert r.status_code == 401

    def test_wrong_token_rejected(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/projects", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401

    def test_correct_token_allowed(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/projects", headers={"Authorization": "Bearer secret"})
        assert r.status_code == 200

    def test_health_open(self, tmp_path: Path) -> None:
        client, _ = _client(tmp_path, api_token="secret")
        r = client.get("/health")
        assert r.status_code == 200
