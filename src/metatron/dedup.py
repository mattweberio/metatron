"""Deduplication pipeline.

Two phases per refresh:

  Phase A (cheap, per-item):
    - L1: exact canonical-URL match → drop as duplicate.
    - L2: normalized-title match (lowercase, punctuation stripped, common
      newsroom prefixes removed) → attach to that existing article's cluster.

  Phase B (batched, one LLM call):
    - For every candidate that survived A, pair it with the recent-history
      articles whose token overlap exceeds ``llm_threshold``.
    - Send the union of (candidates + their candidate-history peers) to
      Claude in a single batched prompt asking "which of these report the
      same story?".
    - Apply the returned clusters: each candidate either joins an
      existing cluster (matched against history) or starts a new one
      with another candidate.

This collapses dozens of per-pair CLI calls (each with ~5–10 s overhead)
into one prompt, while still giving the model rich pairwise context to
work with.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Iterable

from metatron.llm import BatchJudge, ClusterItem
from metatron.normalize import canonicalize_url, jaccard, normalize_title, tokenize

logger = logging.getLogger(__name__)


@dataclass
class DedupConfig:
    llm_threshold: float = 0.12  # min token overlap for a history pairing to be sent to the LLM
    history_pair_cap: int = 5    # cap candidate-history peers added per candidate


@dataclass
class CheapDecision:
    """Result of Phase A (cheap layers)."""

    status: str  # "duplicate" | "cluster" | "candidate"
    canonical_article_id: str | None = None
    cluster_id: str | None = None
    reason: str = ""


def cheap_decide(
    candidate: dict[str, Any], history: list[dict[str, Any]]
) -> CheapDecision:
    """Run Phase A (URL + normalized-title layers).

    Returns:
      - status="duplicate": exact canonical URL already exists.
      - status="cluster":   normalized title matches an existing article.
      - status="candidate": needs LLM review in Phase B.
    """
    cand_url = candidate.get("canonical_url") or canonicalize_url(
        candidate.get("source_url", "")
    )
    cand_title_norm = normalize_title(candidate.get("title", ""))

    for row in history:
        if row.get("canonical_url") and row["canonical_url"] == cand_url:
            return CheapDecision(
                status="duplicate",
                canonical_article_id=row["id"],
                cluster_id=row.get("cluster_id"),
                reason="canonical url match",
            )

    for row in history:
        if cand_title_norm and normalize_title(row.get("title", "")) == cand_title_norm:
            return CheapDecision(
                status="cluster",
                canonical_article_id=row["id"],
                cluster_id=row.get("cluster_id"),
                reason="normalized title match",
            )

    return CheapDecision(status="candidate", reason="needs LLM review")


@dataclass
class BatchPlan:
    """Inputs for the batched LLM call.

    ``items`` contains every article — both new candidates and history
    articles selected as their token-overlap peers — that the model will
    receive. ``candidate_ids`` is the subset that are new (not yet
    inserted). The result maps candidate ref_id → list of history ref_ids
    the model said cover the same story.
    """

    items: list[ClusterItem]
    candidate_ids: set[str]


def build_batch_plan(
    candidates: list[dict[str, Any]],
    history: list[dict[str, Any]],
    *,
    config: DedupConfig | None = None,
) -> BatchPlan:
    """Pick the set of articles the LLM should see in one prompt.

    Every candidate is included. For each candidate we add the top
    ``history_pair_cap`` history rows whose token overlap with the
    candidate exceeds ``llm_threshold``. Each row is included at most
    once even if multiple candidates peer with it.
    """
    cfg = config or DedupConfig()

    items_by_id: dict[str, ClusterItem] = {}
    candidate_ids: set[str] = set()

    for cand in candidates:
        rid = _candidate_ref_id(cand)
        cand["_ref_id"] = rid
        items_by_id[rid] = _as_cluster_item(rid, cand)
        candidate_ids.add(rid)

    if not history:
        return BatchPlan(items=list(items_by_id.values()), candidate_ids=candidate_ids)

    history_token_cache: dict[str, set[str]] = {}

    def hist_tokens(row: dict[str, Any]) -> set[str]:
        rid = row["id"]
        if rid not in history_token_cache:
            history_token_cache[rid] = tokenize(_lead_text(row))
        return history_token_cache[rid]

    for cand in candidates:
        cand_tokens = tokenize(_lead_text(cand))
        if not cand_tokens:
            continue
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in history:
            score = jaccard(cand_tokens, hist_tokens(row))
            if score >= cfg.llm_threshold:
                scored.append((score, row))
        scored.sort(key=lambda t: t[0], reverse=True)
        for _, row in scored[: cfg.history_pair_cap]:
            rid = row["id"]
            if rid not in items_by_id:
                items_by_id[rid] = _as_cluster_item(rid, row)

    return BatchPlan(items=list(items_by_id.values()), candidate_ids=candidate_ids)


def run_batch(
    plan: BatchPlan, judge: BatchJudge
) -> dict[str, list[str]]:
    """Run the single LLM call and return candidate_id → [matched_ref_ids].

    Non-candidate IDs in the returned mapping are filtered out by the
    caller (they are history rows that grouped with a candidate).
    """
    if not judge.enabled or len(plan.items) < 2:
        return {}

    groups = judge.cluster(plan.items)
    if not groups:
        return {}

    out: dict[str, list[str]] = {}
    for group in groups:
        cand_in_group = [r for r in group.ref_ids if r in plan.candidate_ids]
        other_in_group = [r for r in group.ref_ids if r not in plan.candidate_ids]
        for cid in cand_in_group:
            peers = [r for r in group.ref_ids if r != cid]
            out.setdefault(cid, []).extend(peers)
        _ = other_in_group  # noqa: F841 — informational only
    return out


# ── helpers ──────────────────────────────────────────────────────────────


def _candidate_ref_id(candidate: dict[str, Any]) -> str:
    """A stable, short ID for a not-yet-inserted candidate."""
    seed = (
        candidate.get("canonical_url", "")
        or candidate.get("source_url", "")
        or candidate.get("title", "")
    )
    return "C-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10]


def _as_cluster_item(ref_id: str, article: dict[str, Any]) -> ClusterItem:
    return ClusterItem(
        ref_id=ref_id,
        title=article.get("title", "") or "",
        summary=_lead_text(article),
        source=article.get("source", "") or "",
    )


def _lead_text(article: dict[str, Any]) -> str:
    title = article.get("title", "") or ""
    summary = article.get("summary", "") or ""
    body = article.get("body", "") or ""
    return f"{title}\n{summary}\n{body[:400]}".strip()
