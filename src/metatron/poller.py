"""Background feed poller.

Wakes every ``tick_seconds`` and polls any feed whose ``last_polled +
poll_interval_seconds`` is in the past. Each fetched item runs through the
dedup pipeline and lands in the articles table.

Also exposes ``refresh_project_now`` so the API's POST /refresh handler can
do a synchronous one-shot poll for a single project.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from metatron.db import Database, _now_iso
from metatron.dedup import DedupConfig, decide
from metatron.fetcher import FeedFetchError, enrich_article, parse_feed
from metatron.llm import SameStoryJudge
from metatron.normalize import canonicalize_url

logger = logging.getLogger(__name__)


class Poller:
    """Async background poller that runs alongside the FastAPI app."""

    def __init__(
        self,
        *,
        db: Database,
        judge: SameStoryJudge,
        tick_seconds: int = 60,
        feed_timeout_seconds: int = 30,
        dedup_config: DedupConfig | None = None,
    ) -> None:
        self.db = db
        self.judge = judge
        self.tick_seconds = tick_seconds
        self.feed_timeout_seconds = feed_timeout_seconds
        self.dedup_config = dedup_config or DedupConfig()
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        loop = asyncio.get_event_loop()
        self._stop_event = asyncio.Event()
        self._task = loop.create_task(self._run(), name="metatron-poller")
        logger.info("Background poller started")

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=10.0)
            except asyncio.TimeoutError:
                self._task.cancel()
        logger.info("Background poller stopped")

    async def _run(self) -> None:
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                await asyncio.get_running_loop().run_in_executor(None, self._tick)
            except Exception as e:  # noqa: BLE001 - keep loop alive
                logger.exception("Poller tick failed: %s", e)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.tick_seconds)
            except asyncio.TimeoutError:
                pass

    def _tick(self) -> None:
        due = self.db.list_due_feeds()
        if not due:
            return
        for feed in due:
            poll_one_feed(
                feed,
                self.db,
                self.judge,
                self.dedup_config,
                self.feed_timeout_seconds,
            )


def poll_one_feed(
    feed: dict[str, Any],
    db: Database,
    judge: SameStoryJudge,
    dedup_config: DedupConfig,
    feed_timeout_seconds: int,
) -> dict[str, int]:
    """Fetch one feed, dedup its items, store results. Returns counts."""
    stats = {"polled": 1, "new_articles": 0, "duplicates": 0, "cluster_joins": 0}
    try:
        items = parse_feed(
            feed["url"],
            source_name=feed.get("name") or None,
            timeout=feed_timeout_seconds,
        )
    except FeedFetchError as e:
        logger.warning("Feed %s failed: %s", feed["url"], e)
        db.mark_feed_polled(feed["id"], error=str(e)[:500])
        return stats

    project_id = feed["project_id"]
    history = db.recent_articles_for_dedup(project_id, days=7)

    for item in items:
        canonical = canonicalize_url(item.source_url)
        if not canonical:
            continue

        if db.get_article_by_canonical_url(project_id, canonical):
            stats["duplicates"] += 1
            continue

        candidate = {
            "project_id": project_id,
            "canonical_url": canonical,
            "source_url": item.source_url,
            "source": item.source,
            "title": item.title,
            "summary": item.summary,
            "body": item.body,
            "published": item.published.isoformat() if item.published else None,
        }

        decision = decide(candidate, history, judge, config=dedup_config)

        if decision.status == "duplicate":
            stats["duplicates"] += 1
            continue

        if decision.status == "cluster":
            cluster_id = decision.cluster_id
            if cluster_id is None and decision.canonical_article_id:
                cluster_id = db.create_cluster(project_id, decision.canonical_article_id)
                db.attach_to_cluster(decision.canonical_article_id, cluster_id)
            if cluster_id:
                candidate["cluster_id"] = cluster_id
                inserted = db.insert_article(candidate)
                history.append(inserted)
                stats["cluster_joins"] += 1
                continue

        inserted = db.insert_article(candidate)
        history.append(inserted)
        stats["new_articles"] += 1

    db.mark_feed_polled(feed["id"], error=None)
    return stats


def refresh_project_now(
    project_id: str,
    db: Database,
    judge: SameStoryJudge,
    dedup_config: DedupConfig,
    feed_timeout_seconds: int,
) -> dict[str, int]:
    """Synchronously poll every feed in a project. Returns aggregated stats."""
    feeds = db.list_feeds(project_id)
    totals = {"polled": 0, "new_articles": 0, "duplicates": 0, "cluster_joins": 0}
    for feed in feeds:
        if not feed.get("enabled"):
            continue
        stats = poll_one_feed(feed, db, judge, dedup_config, feed_timeout_seconds)
        for k in totals:
            totals[k] += stats.get(k, 0)
    return totals
