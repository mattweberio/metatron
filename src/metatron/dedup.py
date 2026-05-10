"""Layered deduplication pipeline.

Given a candidate article and the project's recent history, decide whether
this article is new (start its own cluster) or a duplicate of an existing
story (join that cluster, do not surface).

Layers, cheap to expensive:
  L1. Canonical URL match — exact duplicate, drop.
  L2. Normalized title match — same headline modulo prefix/punct, attach.
  L3. Token overlap (Jaccard ≥ token_threshold) on title + lead — candidate
      pair, advance to L4.
  L4. Sonnet "same story?" yes/no — definitive merge or keep-separate.

When the LLM is disabled (no API key configured), L4 is conservative:
candidates that did not collapse at L1/L2 are treated as NEW stories. We
prefer a few duplicates surviving over silently merging different stories.

Returns a ``DedupDecision`` with one of:
  - ``status='new'``         — first time we've seen this story
  - ``status='duplicate'``   — exact dupe of an existing article
  - ``status='cluster'``     — joins an existing cluster (same story,
                                different outlet)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from metatron.llm import JudgmentInput, SameStoryJudge, Verdict
from metatron.normalize import canonicalize_url, jaccard, normalize_title, tokenize

logger = logging.getLogger(__name__)


@dataclass
class DedupConfig:
    token_threshold: float = 0.45
    llm_threshold: float = 0.12


@dataclass
class DedupDecision:
    status: str  # "new" | "duplicate" | "cluster"
    canonical_article_id: str | None = None
    cluster_id: str | None = None
    reason: str = ""


def decide(
    candidate: dict[str, Any],
    history: list[dict[str, Any]],
    judge: SameStoryJudge,
    *,
    config: DedupConfig | None = None,
) -> DedupDecision:
    """Run the layered pipeline. ``candidate`` and ``history`` are dicts
    shaped like article rows from the db module (canonical_url, title,
    summary, body, cluster_id, id).
    """
    cfg = config or DedupConfig()
    cand_url = candidate.get("canonical_url") or canonicalize_url(
        candidate.get("source_url", "")
    )
    cand_title_norm = normalize_title(candidate.get("title", ""))
    cand_text = _lead_text(candidate)
    cand_tokens = tokenize(cand_text)

    # L1 — canonical URL match
    for row in history:
        if row.get("canonical_url") and row["canonical_url"] == cand_url:
            return DedupDecision(
                status="duplicate",
                canonical_article_id=row["id"],
                cluster_id=row.get("cluster_id"),
                reason="canonical url match",
            )

    # L2 — normalized title match
    for row in history:
        if cand_title_norm and normalize_title(row.get("title", "")) == cand_title_norm:
            return DedupDecision(
                status="cluster",
                canonical_article_id=row["id"],
                cluster_id=row.get("cluster_id"),
                reason="normalized title match",
            )

    # L3 — token overlap shortlist
    shortlist: list[tuple[float, dict[str, Any]]] = []
    for row in history:
        row_tokens = tokenize(_lead_text(row))
        score = jaccard(cand_tokens, row_tokens)
        if score >= cfg.llm_threshold:
            shortlist.append((score, row))
    shortlist.sort(key=lambda t: t[0], reverse=True)

    if not shortlist:
        return DedupDecision(status="new", reason="no shortlist match")

    # If overlap is very strong and judge unavailable, still take the call.
    top_score, top_row = shortlist[0]
    if top_score >= cfg.token_threshold and not judge.enabled:
        return DedupDecision(
            status="cluster",
            canonical_article_id=top_row["id"],
            cluster_id=top_row.get("cluster_id"),
            reason=f"token overlap {top_score:.2f} (no LLM)",
        )

    # L4 — LLM tiebreaker
    if judge.enabled:
        for score, row in shortlist[:5]:  # cap at top 5 to bound cost
            verdict = judge.judge(
                JudgmentInput(
                    title_a=candidate.get("title", ""),
                    body_a=_lead_text(candidate),
                    source_a=candidate.get("source", ""),
                    title_b=row.get("title", ""),
                    body_b=_lead_text(row),
                    source_b=row.get("source", ""),
                )
            )
            if verdict == Verdict.SAME:
                return DedupDecision(
                    status="cluster",
                    canonical_article_id=row["id"],
                    cluster_id=row.get("cluster_id"),
                    reason=f"LLM verdict same (overlap {score:.2f})",
                )

    return DedupDecision(status="new", reason="no LLM match")


def _lead_text(article: dict[str, Any]) -> str:
    """Compose a comparable text from title + summary + first chunk of body."""
    title = article.get("title", "") or ""
    summary = article.get("summary", "") or ""
    body = article.get("body", "") or ""
    return f"{title}\n{summary}\n{body[:600]}"
