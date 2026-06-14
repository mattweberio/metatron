"""Feed poller — fetch all feeds, dedup in one batched LLM call, store.

Per refresh / poll-tick:

  1. Mark every due feed "polled" (claims it against concurrent runs).
  2. Fetch and parse each feed.
  3. Run the cheap dedup layers (URL + normalized title) per item; either
     drop it as an exact duplicate or attach it to an existing cluster.
  4. For the items that survive, build one BatchPlan and call the LLM
     once. Apply the returned groupings.
  5. Insert candidates as either: a new article, a join to an existing
     cluster, or a new cluster formed across candidates.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from metatron.db import Database
from metatron.dedup import DedupConfig, build_batch_plan, cheap_decide, run_batch
from metatron.fetcher import FeedFetchError, parse_feed
from metatron.llm import BatchJudge
from metatron.normalize import canonicalize_url

logger = logging.getLogger(__name__)


@dataclass
class PollStats:
    polled: int = 0
    new_articles: int = 0
    duplicates: int = 0
    cluster_joins: int = 0
    feed_errors: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "polled": self.polled,
            "new_articles": self.new_articles,
            "duplicates": self.duplicates,
            "cluster_joins": self.cluster_joins,
            "feed_errors": self.feed_errors,
        }


class Poller:
    """Async background poller that runs alongside the FastAPI app."""

    def __init__(
        self,
        *,
        db: Database,
        judge: BatchJudge,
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
        by_project: dict[str, list[dict[str, Any]]] = {}
        for feed in due:
            by_project.setdefault(feed["project_id"], []).append(feed)
        for project_id, feeds in by_project.items():
            poll_feeds(
                project_id,
                feeds,
                self.db,
                self.judge,
                self.dedup_config,
                self.feed_timeout_seconds,
            )


# ── core poll routine ────────────────────────────────────────────────────


def poll_feeds(
    project_id: str,
    feeds: list[dict[str, Any]],
    db: Database,
    judge: BatchJudge,
    dedup_config: DedupConfig,
    feed_timeout_seconds: int,
) -> PollStats:
    """Fetch and dedup a batch of feeds for one project, with one LLM call."""
    stats = PollStats()
    if not feeds:
        return stats

    # Claim everything immediately so concurrent polls don't pile on.
    for feed in feeds:
        db.mark_feed_polled(feed["id"], error=None)

    # --- Phase 1: fetch all feeds, gather raw candidates ---
    raw: list[tuple[dict[str, Any], dict[str, Any]]] = []  # (feed_row, parsed_item)
    for feed in feeds:
        stats.polled += 1
        try:
            items = parse_feed(
                feed["url"],
                source_name=feed.get("name") or None,
                timeout=feed_timeout_seconds,
            )
        except FeedFetchError as e:
            logger.warning("Feed %s failed: %s", feed["url"], e)
            db.mark_feed_polled(feed["id"], error=str(e)[:500])
            stats.feed_errors += 1
            continue
        for item in items:
            raw.append((feed, item))

    if not raw:
        return stats

    # --- Phase 2: cheap layers + collect survivors for LLM batching ---
    history = db.recent_articles_for_dedup(project_id, days=7)
    seen_canonicals: set[str] = set()

    candidates: list[dict[str, Any]] = []
    # Candidates joining clusters via cheap layers — keyed by the candidate
    # dict's id() to avoid relying on yet-to-be-built _ref_id.
    cheap_links: dict[int, tuple[str | None, str | None, str | None]] = {}
    # (cluster_id, history_article_id, peer_candidate_id_marker)

    for feed, item in raw:
        canonical = canonicalize_url(item.source_url)
        if not canonical:
            continue
        if canonical in seen_canonicals:
            stats.duplicates += 1
            continue
        if db.get_article_by_canonical_url(project_id, canonical):
            stats.duplicates += 1
            seen_canonicals.add(canonical)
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
            "category": feed.get("category", ""),
        }

        # Cheap-decide against history plus already-queued candidates (so a
        # near-identical second-feed copy of the same headline within the
        # same poll joins the first one's cluster without needing the LLM).
        within_batch_history = history + [
            {"id": f"_cand_{id(c)}", **c} for c in candidates
        ]
        decision = cheap_decide(candidate, within_batch_history)

        if decision.status == "duplicate":
            stats.duplicates += 1
            seen_canonicals.add(canonical)
            continue

        seen_canonicals.add(canonical)

        if decision.status == "cluster":
            history_id = decision.canonical_article_id
            if history_id and history_id.startswith("_cand_"):
                # Matched another in-batch candidate; resolve to a real
                # cluster after that candidate is inserted.
                cheap_links[id(candidate)] = (None, None, history_id)
            else:
                cheap_links[id(candidate)] = (
                    decision.cluster_id,
                    decision.canonical_article_id,
                    None,
                )

        candidates.append(candidate)

    if not candidates:
        return stats

    # --- Phase 3: one LLM call across ALL surviving candidates + their peers ---
    plan = build_batch_plan(candidates, history, config=dedup_config)
    matches = run_batch(plan, judge) if judge.enabled else {}

    # Map ref_id → candidate dict for easy lookup
    by_ref = {c["_ref_id"]: c for c in candidates}
    history_ref_to_id = {row["id"]: row for row in history}

    # --- Phase 4: write articles, respecting both cheap and LLM clusters ---
    # Track per-candidate cluster assignment by id(candidate). After insertion,
    # also map the in-batch marker "_cand_<id>" to the real article id so
    # later candidates with cheap_links pointing at it can resolve.
    candidate_to_inserted: dict[int, dict[str, Any]] = {}

    for cand in candidates:
        ref = cand.pop("_ref_id", None)
        cluster_id_to_use: str | None = None

        # (a) cheap layer linkage: either existing history or another candidate
        cheap = cheap_links.get(id(cand))
        if cheap is not None:
            existing_cluster, existing_article, peer_marker = cheap
            if peer_marker is not None:
                # peer_marker = "_cand_<id(peer_cand)>"
                peer_id = int(peer_marker.removeprefix("_cand_"))
                peer_inserted = candidate_to_inserted.get(peer_id)
                if peer_inserted is not None:
                    cluster_id_to_use = peer_inserted.get(
                        "cluster_id"
                    ) or _ensure_cluster(db, project_id, peer_inserted["id"])
                    # Backfill the peer's cluster_id so future siblings see it.
                    peer_inserted["cluster_id"] = cluster_id_to_use
            elif existing_cluster:
                cluster_id_to_use = existing_cluster
            elif existing_article:
                cluster_id_to_use = _ensure_cluster(db, project_id, existing_article)

        # (b) LLM peers — existing history or another candidate
        if cluster_id_to_use is None and ref is not None:
            peers = matches.get(ref, [])
            for peer_ref in peers:
                if peer_ref in history_ref_to_id:
                    peer = history_ref_to_id[peer_ref]
                    cluster_id_to_use = peer.get("cluster_id") or _ensure_cluster(
                        db, project_id, peer["id"]
                    )
                    break
            if cluster_id_to_use is None:
                for peer_ref in peers:
                    if peer_ref in by_ref and by_ref[peer_ref].get("cluster_id"):
                        cluster_id_to_use = by_ref[peer_ref]["cluster_id"]
                        break

        if cluster_id_to_use:
            cand["cluster_id"] = cluster_id_to_use

        inserted = db.insert_article(cand)
        if inserted is None:
            stats.duplicates += 1
            continue

        # If LLM peers exist but pointed at not-yet-inserted candidates,
        # open a fresh cluster around this article so peers can attach.
        if cluster_id_to_use is None and ref is not None and matches.get(ref):
            new_cluster_id = db.create_cluster(project_id, inserted["id"])
            db.attach_to_cluster(inserted["id"], new_cluster_id)
            inserted["cluster_id"] = new_cluster_id
            cand["cluster_id"] = new_cluster_id

        candidate_to_inserted[id(cand)] = inserted

        if cluster_id_to_use:
            stats.cluster_joins += 1
        else:
            stats.new_articles += 1

    return stats


def refresh_project_now(
    project_id: str,
    db: Database,
    judge: BatchJudge,
    dedup_config: DedupConfig,
    feed_timeout_seconds: int,
) -> dict[str, int]:
    """Synchronously poll every enabled feed in a project — single LLM call."""
    feeds = [f for f in db.list_feeds(project_id) if f.get("enabled")]
    stats = poll_feeds(project_id, feeds, db, judge, dedup_config, feed_timeout_seconds)
    return stats.as_dict()


def _ensure_cluster(
    db: Database, project_id: str, canonical_article_id: str
) -> str:
    """Find or create the cluster for ``canonical_article_id``."""
    article = db.get_article(canonical_article_id)
    if article and article.get("cluster_id"):
        return article["cluster_id"]
    cluster_id = db.create_cluster(project_id, canonical_article_id)
    db.attach_to_cluster(canonical_article_id, cluster_id)
    return cluster_id
