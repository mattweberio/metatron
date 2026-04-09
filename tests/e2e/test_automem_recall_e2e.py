"""End-to-end AutoMem recall tests — verify vector search actually works.

These tests store memories with real content, wait for embedding,
then recall by semantic similarity and verify the RIGHT memories
come back. This is what would have caught the 3072/768 dimension
mismatch and the placeholder vector problem.

Run with: python -m pytest tests/e2e/ -x -v
Requires: AutoMem running on localhost:8001 with working embeddings
"""

import os
import time
import uuid

import pytest
import requests

AUTOMEM_URL = os.environ.get("AUTOMEM_URL", "http://localhost:8001")
AUTOMEM_TOKEN = os.environ.get(
    "AUTOMEM_API_TOKEN",
    os.environ.get("AUTOMEM_TOKEN", "automem-local-token-455755308a50e4144afd00150be35cd4"),
)
HEADERS = {"Authorization": f"Bearer {AUTOMEM_TOKEN}", "Content-Type": "application/json"}
EMBED_WAIT = 10  # seconds for embedding + enrichment to process


def _check_automem() -> bool:
    try:
        return requests.get(f"{AUTOMEM_URL}/health", headers=HEADERS, timeout=5).ok
    except Exception:
        return False


def _store(content: str, tags: list[str] | None = None) -> str:
    resp = requests.post(
        f"{AUTOMEM_URL}/memory",
        headers=HEADERS,
        json={"content": content, "tags": tags or [], "importance": 0.5},
        timeout=10,
    )
    data = resp.json()
    mid = data.get("memory_id") or data.get("id")
    assert mid, f"Store failed: {data}"
    return mid


def _recall(query: str, tags: str | None = None, limit: int = 5) -> list[dict]:
    params: dict = {"query": query, "limit": str(limit)}
    if tags:
        params["tags"] = tags
    resp = requests.get(f"{AUTOMEM_URL}/recall", headers=HEADERS, params=params, timeout=10)
    data = resp.json()
    return data.get("memories", data.get("results", []))


def _delete(mid: str) -> None:
    requests.delete(f"{AUTOMEM_URL}/memory/{mid}", headers=HEADERS, timeout=10)


pytestmark = pytest.mark.skipif(not _check_automem(), reason="AutoMem not available")


class TestSemanticRecall:
    """Verify that vector search returns semantically relevant results."""

    stored: list[str] = []

    @pytest.fixture(autouse=True)
    def cleanup(self):
        self.stored = []
        yield
        for mid in self.stored:
            _delete(mid)

    def _store_and_track(self, content: str, tags: list[str] | None = None) -> str:
        mid = _store(content, tags)
        self.stored.append(mid)
        return mid

    def test_semantic_match_not_keyword(self):
        """Query should match by meaning, not just keywords."""
        self._store_and_track("The deployment pipeline keeps failing on the staging server")
        self._store_and_track("My favorite color is blue and I like pizza")
        time.sleep(EMBED_WAIT)

        results = _recall("CI/CD build broken in staging environment")
        contents = [m.get("content", m.get("memory", {}).get("content", "")) for m in results]

        # "deployment pipeline failing on staging" should match "CI/CD build broken in staging"
        # "favorite color blue pizza" should NOT match
        found_relevant = any("deployment" in c or "pipeline" in c or "staging" in c for c in contents)
        assert found_relevant, f"Semantic match failed. Got: {[c[:60] for c in contents]}"

    def test_vector_score_nonzero_for_relevant(self):
        """Relevant memories should have real vector scores, not zero."""
        unique = f"uniq-{uuid.uuid4().hex[:8]}"
        self._store_and_track(f"{unique} Python asyncio event loop best practices for web servers")
        time.sleep(EMBED_WAIT)

        results = _recall(f"{unique} async programming patterns in Python")
        # Find our specific memory by the unique token
        our_results = [m for m in results
                       if unique in m.get("content", m.get("memory", {}).get("content", ""))]
        assert len(our_results) > 0, f"Our test memory not found in results"

        sc = our_results[0].get("score_components", {})
        vec_score = sc.get("vector", 0)
        assert vec_score > 0.3, f"Vector score too low for relevant match: {vec_score}"

    def test_tag_filtered_recall_with_vector(self):
        """Tag filtering should work alongside vector search."""
        self._store_and_track("User prefers dark mode in all editors", tags=["user-preference"])
        self._store_and_track("The server uses dark theme CSS", tags=["project-note"])
        time.sleep(EMBED_WAIT)

        results = _recall("dark mode preference", tags="user-preference")
        contents = [m.get("content", m.get("memory", {}).get("content", "")) for m in results]

        # Should find the preference, not the CSS note
        found_pref = any("prefers dark mode" in c for c in contents)
        assert found_pref, f"Tag-filtered recall failed. Got: {[c[:60] for c in contents]}"

    def test_newly_stored_memory_is_recallable(self):
        """A memory stored right now should be findable within seconds."""
        unique = f"unique-test-{uuid.uuid4().hex[:8]}"
        self._store_and_track(f"This is a {unique} memory about quantum computing research")
        time.sleep(EMBED_WAIT)

        results = _recall(f"{unique} quantum computing")
        contents = [m.get("content", m.get("memory", {}).get("content", "")) for m in results]
        found = any(unique in c for c in contents)
        assert found, f"Newly stored memory not recallable. Query: '{unique}', Got: {[c[:60] for c in contents]}"


class TestRecallQuality:
    """Verify recall returns the most relevant results first."""

    stored: list[str] = []

    @pytest.fixture(autouse=True)
    def cleanup(self):
        self.stored = []
        yield
        for mid in self.stored:
            _delete(mid)

    def _store_and_track(self, content: str, tags: list[str] | None = None) -> str:
        mid = _store(content, tags)
        self.stored.append(mid)
        return mid

    def test_most_relevant_ranks_first(self):
        """The most semantically similar memory should rank highest."""
        self._store_and_track("We chose PostgreSQL for the main database because of ACID compliance")
        self._store_and_track("The team went hiking last weekend in the mountains")
        self._store_and_track("MySQL was considered but rejected due to locking issues")
        time.sleep(EMBED_WAIT)

        results = _recall("database selection decision SQL")
        if len(results) >= 2:
            top_content = results[0].get("content", results[0].get("memory", {}).get("content", ""))
            assert "PostgreSQL" in top_content or "MySQL" in top_content or "database" in top_content, (
                f"Top result should be about databases, got: {top_content[:80]}"
            )
