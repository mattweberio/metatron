"""End-to-end feedback loop tests.

Two types of tests:
1. AutoMem connectivity: verify store and recall work (may fail if embedding queue is stalled)
2. Scorer pipeline: verify the full feedback→vector→ranking pipeline with realistic data structures

Run with: python -m pytest tests/e2e/ -x -v
"""

import json
import os
import time
import uuid

import pytest
import requests

from metatron.domain.scorer import (
    build_preference_vector,
    extract_feedback_category,
    extract_feedback_signal,
    extract_feedback_source,
    rank_by_preference,
    score_item,
)
from metatron.models import FeedItem

AUTOMEM_URL = os.environ.get("AUTOMEM_URL", "http://localhost:8001")
AUTOMEM_TOKEN = os.environ.get(
    "AUTOMEM_API_TOKEN",
    os.environ.get("AUTOMEM_TOKEN", "automem-local-token-455755308a50e4144afd00150be35cd4"),
)


def _check_automem() -> bool:
    try:
        resp = requests.get(
            f"{AUTOMEM_URL}/health",
            headers={"Authorization": f"Bearer {AUTOMEM_TOKEN}"},
            timeout=5,
        )
        return resp.ok
    except Exception:
        return False


def _store_memory(content: str, tags: list[str], metadata: dict) -> str | None:
    resp = requests.post(
        f"{AUTOMEM_URL}/memory",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {AUTOMEM_TOKEN}",
        },
        json={
            "content": content,
            "tags": tags,
            "type": "Context",
            "importance": 0.6,
            "metadata": metadata,
        },
        timeout=10,
    )
    data = resp.json()
    return data.get("memory_id") or data.get("id")


def _get_memory(memory_id: str) -> dict | None:
    resp = requests.get(
        f"{AUTOMEM_URL}/memory/{memory_id}",
        headers={"Authorization": f"Bearer {AUTOMEM_TOKEN}"},
        timeout=10,
    )
    if resp.status_code == 404:
        return None
    data = resp.json()
    return data.get("memory", data)


def _delete_memory(memory_id: str) -> None:
    requests.delete(
        f"{AUTOMEM_URL}/memory/{memory_id}",
        headers={"Authorization": f"Bearer {AUTOMEM_TOKEN}"},
        timeout=10,
    )


pytestmark = pytest.mark.skipif(
    not _check_automem(),
    reason="AutoMem not available at localhost:8001",
)


def _make_slack_feedback(title: str, category: str, source: str, rating: str) -> dict:
    """Build a memory dict exactly as it would come from the Slack bot + AutoMem recall."""
    kind = "article"
    tag_action = "prefer" if rating == "good" else "avoid"
    verb = "liked" if rating == "good" else "disliked"
    return {
        "content": f'User {verb} article: "{title}" ({category}). Source: {source}.',
        "tags": [
            "sentinel:item:feedback",
            f"sentinel:item:feedback:{kind}",
            f"sentinel:feedback:{tag_action}:{category}",
        ],
        "metadata": {
            "source": "homura-sentinel",  # placeholder
            "run_type": "item_feedback",
            "category": category,
            "article_source": source,  # real source
            "rating": rating,
        },
    }


# ---------------------------------------------------------------------------
# AutoMem Store/Retrieve Tests
# ---------------------------------------------------------------------------


class TestAutoMemStore:
    """Verify AutoMem can store and retrieve memories by ID."""

    stored_ids: list[str] = []

    @pytest.fixture(autouse=True)
    def cleanup(self):
        self.stored_ids = []
        yield
        for mid in self.stored_ids:
            _delete_memory(mid)

    def test_store_returns_id(self):
        mid = _store_memory("test store", ["e2e:test"], {})
        assert mid is not None, "Store returned no ID"
        self.stored_ids.append(mid)

    def test_stored_memory_retrievable_by_id(self):
        mid = _store_memory(
            "retrievable test",
            ["sentinel:item:feedback", "e2e:test"],
            {"source": "homura-sentinel", "article_source": "BBC", "rating": "good", "category": "tech"},
        )
        assert mid is not None
        self.stored_ids.append(mid)

        mem = _get_memory(mid)
        assert mem is not None, f"Memory {mid} not found by direct ID lookup"
        assert "retrievable test" in mem.get("content", "")

    def test_stored_feedback_has_correct_tags(self):
        mid = _store_memory(
            'User liked article: "Test" (tech). Source: HN.',
            ["sentinel:item:feedback", "sentinel:feedback:prefer:tech"],
            {"source": "homura-sentinel", "article_source": "HN", "rating": "good", "category": "tech"},
        )
        assert mid is not None
        self.stored_ids.append(mid)

        mem = _get_memory(mid)
        assert mem is not None
        tags = mem.get("tags", [])
        assert "sentinel:item:feedback" in tags
        assert "sentinel:feedback:prefer:tech" in tags

    def test_stored_feedback_has_metadata(self):
        mid = _store_memory(
            'User liked article: "Test" (tech). Source: Verge.',
            ["sentinel:item:feedback"],
            {"source": "homura-sentinel", "article_source": "The Verge", "rating": "good", "category": "tech"},
        )
        assert mid is not None
        self.stored_ids.append(mid)

        mem = _get_memory(mid)
        assert mem is not None
        metadata = mem.get("metadata", {})
        assert metadata.get("article_source") == "The Verge"
        assert metadata.get("rating") == "good"
        assert metadata.get("category") == "tech"


# ---------------------------------------------------------------------------
# Scorer Pipeline Tests (no AutoMem recall dependency)
# ---------------------------------------------------------------------------


class TestScorerPipeline:
    """Full feedback→vector→ranking pipeline using realistic data structures.

    These tests use the exact memory format the Slack bot produces,
    but feed them directly to the scorer without requiring AutoMem recall.
    This isolates the scorer logic from AutoMem's embedding latency.
    """

    def test_extract_signal_from_slack_feedback(self):
        fb = _make_slack_feedback("Test", "tech", "HN", "good")
        signal = extract_feedback_signal(fb["metadata"], fb["tags"])
        assert signal == "positive"

    def test_extract_signal_negative(self):
        fb = _make_slack_feedback("Test", "tech", "HN", "poor")
        signal = extract_feedback_signal(fb["metadata"], fb["tags"])
        assert signal == "negative"

    def test_extract_category_from_metadata(self):
        fb = _make_slack_feedback("Test", "ai", "ArXiv", "good")
        cat = extract_feedback_category(fb["metadata"], fb["tags"])
        assert cat == "ai"

    def test_extract_category_from_tags_fallback(self):
        fb = _make_slack_feedback("Test", "tech", "HN", "good")
        # Remove category from metadata to test tag fallback
        del fb["metadata"]["category"]
        cat = extract_feedback_category(fb["metadata"], fb["tags"])
        assert cat == "tech"

    def test_extract_source_returns_real_source_not_placeholder(self):
        fb = _make_slack_feedback("Test", "tech", "Hacker News", "good")
        source = extract_feedback_source(fb["metadata"])
        assert source == "Hacker News", f"Expected 'Hacker News', got '{source}'"
        assert source != "homura-sentinel", "Source is the placeholder — bug not fixed"

    def test_extract_source_placeholder_only(self):
        # When only the placeholder exists (no article_source)
        source = extract_feedback_source({"source": "homura-sentinel"})
        assert source == "", "Placeholder should be filtered out"

    def test_build_preference_vector_realistic(self):
        memories = [
            _make_slack_feedback("AI Paper", "ai", "ArXiv", "good"),
            _make_slack_feedback("Boring Article", "lifestyle", "BuzzFeed", "poor"),
            _make_slack_feedback("Tech Deep Dive", "tech", "Ars Technica", "good"),
            _make_slack_feedback("Another AI", "ai", "OpenAI Blog", "good"),
        ]
        vector = build_preference_vector(memories)

        assert "ai" in vector.categories
        assert vector.categories["ai"] > 0, "AI category should be positive"
        assert "lifestyle" in vector.categories
        assert vector.categories["lifestyle"] < 0, "Lifestyle should be negative"
        assert "tech" in vector.categories
        assert vector.categories["tech"] > 0

        assert "ArXiv" in vector.sources
        assert vector.sources["ArXiv"] > 0
        assert "BuzzFeed" in vector.sources
        assert vector.sources["BuzzFeed"] < 0

    def test_score_item_with_preferences(self):
        memories = [
            _make_slack_feedback("AI Paper", "ai", "ArXiv", "good"),
            _make_slack_feedback("Boring", "lifestyle", "BuzzFeed", "poor"),
        ]
        vector = build_preference_vector(memories)

        ai_item = FeedItem(
            title="New AI Research",
            url="https://arxiv.org/test",
            source="ArXiv",
            category="ai",
            published="2026-03-15",
            summary="Important AI paper.",
        )
        lifestyle_item = FeedItem(
            title="10 Morning Routines",
            url="https://buzzfeed.com/test",
            source="BuzzFeed",
            category="lifestyle",
            published="2026-03-15",
            summary="Generic listicle.",
        )

        ai_score = score_item(ai_item, vector)
        lifestyle_score = score_item(lifestyle_item, vector)

        assert ai_score > 0, f"AI score should be positive, got {ai_score}"
        assert lifestyle_score < 0, f"Lifestyle score should be negative, got {lifestyle_score}"
        assert ai_score > lifestyle_score

    def test_rank_by_preference_ordering(self):
        memories = [
            _make_slack_feedback("Good Tech", "tech", "Ars Technica", "good"),
            _make_slack_feedback("Bad Lifestyle", "lifestyle", "BuzzFeed", "poor"),
        ]
        vector = build_preference_vector(memories)

        items = [
            FeedItem(title="Lifestyle Article", url="u1", source="BuzzFeed", category="lifestyle", published="2026-03-15", summary="x"),
            FeedItem(title="Neutral Article", url="u2", source="BBC", category="global", published="2026-03-15", summary="x"),
            FeedItem(title="Tech Article", url="u3", source="Ars Technica", category="tech", published="2026-03-15", summary="x"),
        ]

        ranked = rank_by_preference(items, vector)
        assert ranked[0].title == "Tech Article", f"Tech should be first, got '{ranked[0].title}'"
        assert ranked[-1].title == "Lifestyle Article", f"Lifestyle should be last, got '{ranked[-1].title}'"
