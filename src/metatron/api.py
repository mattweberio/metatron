"""FastAPI HTTP surface for Metatron.

One purpose: manage feeds, expose deduplicated articles. No curation, no
personality, no opinions about what's interesting — that's for the caller.

Endpoints:
  POST   /projects                       — create a project
  GET    /projects                       — list projects
  DELETE /projects/{project_id}          — delete a project (cascades)
  POST   /projects/{project_id}/feeds    — add a feed to a project
  GET    /projects/{project_id}/feeds    — list feeds for a project
  DELETE /feeds/{feed_id}                — remove a feed
  GET    /projects/{project_id}/articles — list deduped articles (?since=, ?category=, ?limit=)
  GET    /articles/{article_id}          — fetch one article with body + cluster members
  GET    /projects/{project_id}/articles/{article_id} — same, project-scoped (404 if not in project)
  POST   /projects/{project_id}/refresh  — force a synchronous poll of this project's feeds
  GET    /health                         — liveness probe (no auth)

Authentication: bearer token from config [api].api_token. When the token is
empty, the API is open (dev convenience; configure a token before exposing).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Path as PathParam, Query
from pydantic import BaseModel, Field

from metatron.config import MetatronConfig
from metatron.db import Database
from metatron.dedup import DedupConfig
from metatron.llm import BatchJudge
from metatron.poller import Poller, refresh_project_now

logger = logging.getLogger("metatron.api")


# ── request / response shapes ────────────────────────────────────────────


class CreateProjectIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)


class ProjectOut(BaseModel):
    id: str
    name: str
    created_at: str


class AddFeedIn(BaseModel):
    url: str = Field(..., min_length=1)
    name: str | None = None
    category: str = ""
    poll_interval_seconds: int = 1800


class FeedOut(BaseModel):
    id: str
    project_id: str
    url: str
    name: str
    category: str
    enabled: bool
    poll_interval_seconds: int
    last_polled: str | None
    last_error: str | None


class ArticleOut(BaseModel):
    id: str
    project_id: str
    canonical_url: str
    source_url: str
    source: str
    title: str
    summary: str
    published: str | None
    fetched_at: str
    cluster_id: str | None
    category: str


class ArticleDetailOut(ArticleOut):
    body: str
    cluster_members: list[dict[str, Any]] = []


class RefreshOut(BaseModel):
    polled: int
    new_articles: int
    duplicates: int
    cluster_joins: int
    feed_errors: int = 0


# ── factory ─────────────────────────────────────────────────────────────


def create_app(
    *,
    config: MetatronConfig,
    db: Database,
    judge: BatchJudge,
    poller: Poller | None = None,
) -> FastAPI:
    """Build the FastAPI app wired to the given dependencies."""
    app = FastAPI(title="Metatron", version="0.2.0")

    expected_token = config.api.api_token

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if not expected_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing bearer token")
        token = authorization.removeprefix("Bearer ").strip()
        if token != expected_token:
            raise HTTPException(status_code=401, detail="Invalid bearer token")

    @app.on_event("startup")
    async def _startup() -> None:
        if poller is not None and config.poller.enabled:
            poller.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        if poller is not None:
            await poller.stop()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "llm_enabled": judge.enabled}

    # ── projects ─────────────────────────────────────────────────────────
    @app.post("/projects", response_model=ProjectOut, status_code=201, dependencies=[Depends(require_auth)])
    async def create_project(payload: CreateProjectIn) -> ProjectOut:
        try:
            row = db.create_project(payload.name)
        except Exception as e:
            raise HTTPException(status_code=409, detail=f"Project create failed: {e}") from e
        return ProjectOut(**row)

    @app.get("/projects", response_model=list[ProjectOut], dependencies=[Depends(require_auth)])
    async def list_projects() -> list[ProjectOut]:
        return [ProjectOut(**r) for r in db.list_projects()]

    @app.delete("/projects/{project_id}", status_code=204, dependencies=[Depends(require_auth)])
    async def delete_project(project_id: str = PathParam(...)) -> None:
        if not db.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")

    # ── feeds ────────────────────────────────────────────────────────────
    @app.post(
        "/projects/{project_id}/feeds",
        response_model=FeedOut,
        status_code=201,
        dependencies=[Depends(require_auth)],
    )
    async def add_feed(project_id: str, payload: AddFeedIn) -> FeedOut:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        name = payload.name or _host_of(payload.url)
        try:
            row = db.add_feed(
                project_id=project_id,
                url=payload.url,
                name=name,
                category=payload.category,
                poll_interval_seconds=payload.poll_interval_seconds,
            )
        except Exception as e:
            raise HTTPException(status_code=409, detail=f"Feed add failed: {e}") from e
        return _feed_to_out(row)

    @app.get(
        "/projects/{project_id}/feeds",
        response_model=list[FeedOut],
        dependencies=[Depends(require_auth)],
    )
    async def list_feeds(project_id: str) -> list[FeedOut]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        return [_feed_to_out(r) for r in db.list_feeds(project_id)]

    @app.delete("/feeds/{feed_id}", status_code=204, dependencies=[Depends(require_auth)])
    async def delete_feed(feed_id: str) -> None:
        if not db.delete_feed(feed_id):
            raise HTTPException(status_code=404, detail="Feed not found")

    # ── articles ─────────────────────────────────────────────────────────
    @app.get(
        "/projects/{project_id}/articles",
        response_model=list[ArticleOut],
        dependencies=[Depends(require_auth)],
    )
    async def list_articles(
        project_id: str,
        since: str | None = Query(default=None),
        category: str | None = Query(
            default=None,
            description="Comma-separated category filter (e.g. 'writing,ideas'). "
            "Omit for all categories.",
        ),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[ArticleOut]:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        rows = db.list_articles(
            project_id, since=since, categories=category, limit=limit, deduped=True
        )
        return [_article_to_out(r) for r in rows]

    def _article_detail(row: dict[str, Any]) -> ArticleDetailOut:
        members: list[dict[str, Any]] = []
        if row.get("cluster_id"):
            members = db.article_cluster_members(row["cluster_id"])
        return ArticleDetailOut(
            **_article_to_out(row).model_dump(),
            body=row.get("body", ""),
            cluster_members=members,
        )

    @app.get(
        "/articles/{article_id}",
        response_model=ArticleDetailOut,
        dependencies=[Depends(require_auth)],
    )
    async def get_article(article_id: str) -> ArticleDetailOut:
        row = db.get_article(article_id)
        if not row:
            raise HTTPException(status_code=404, detail="Article not found")
        return _article_detail(row)

    # Project-scoped alias. Consistent with every other article/feed route
    # (which are all /projects/{id}/...), and tighter: it 404s when the
    # article belongs to a different project rather than leaking it.
    @app.get(
        "/projects/{project_id}/articles/{article_id}",
        response_model=ArticleDetailOut,
        dependencies=[Depends(require_auth)],
    )
    async def get_project_article(project_id: str, article_id: str) -> ArticleDetailOut:
        row = db.get_article(article_id)
        if not row or row.get("project_id") != project_id:
            raise HTTPException(status_code=404, detail="Article not found")
        return _article_detail(row)

    # ── on-demand refresh ────────────────────────────────────────────────
    @app.post(
        "/projects/{project_id}/refresh",
        response_model=RefreshOut,
        dependencies=[Depends(require_auth)],
    )
    async def refresh(project_id: str) -> RefreshOut:
        if not db.get_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found")
        loop = asyncio.get_running_loop()
        stats = await loop.run_in_executor(
            None,
            refresh_project_now,
            project_id,
            db,
            judge,
            DedupConfig(),
            config.poller.feed_timeout_seconds,
        )
        return RefreshOut(**stats)

    return app


# ── helpers ─────────────────────────────────────────────────────────────


def _feed_to_out(row: dict[str, Any]) -> FeedOut:
    return FeedOut(
        id=row["id"],
        project_id=row["project_id"],
        url=row["url"],
        name=row["name"],
        category=row.get("category", "") or "",
        enabled=bool(row.get("enabled", 1)),
        poll_interval_seconds=int(row.get("poll_interval_seconds", 1800)),
        last_polled=row.get("last_polled"),
        last_error=row.get("last_error"),
    )


def _article_to_out(row: dict[str, Any]) -> ArticleOut:
    return ArticleOut(
        id=row["id"],
        project_id=row["project_id"],
        canonical_url=row["canonical_url"],
        source_url=row["source_url"],
        source=row["source"],
        title=row["title"],
        summary=row.get("summary", "") or "",
        published=row.get("published"),
        fetched_at=row["fetched_at"],
        cluster_id=row.get("cluster_id"),
        category=row.get("category", "") or "",
    )


def _host_of(url: str) -> str:
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or url
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return url
