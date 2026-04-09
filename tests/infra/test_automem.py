"""Tests for AutoMemClient — REQ-1 through REQ-4, REQ-19, REQ-20."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from metatron.infra.automem import AutoMemClient, create_automem_client


@pytest.fixture()
def client() -> AutoMemClient:
    """A default AutoMemClient for testing."""
    return AutoMemClient(url="http://localhost:8001", api_token="test-token")


class TestConstructor:
    """REQ-2: AutoMemClient accepts url and api_token as constructor parameters."""

    def test_stores_url(self, client: AutoMemClient) -> None:
        assert client.url == "http://localhost:8001"

    def test_stores_api_token(self, client: AutoMemClient) -> None:
        assert client.api_token == "test-token"


class TestHeaders:
    """Verify auth headers use constructor values."""

    def test_bearer_token(self, client: AutoMemClient) -> None:
        headers = client._headers()
        assert headers["Authorization"] == "Bearer test-token"
        assert headers["Content-Type"] == "application/json"


class TestStoreMemory:
    """REQ-1: store_memory wraps POST to /memory.

    All tests use skip_dedup=True to isolate store behavior from dedup logic.
    Dedup integration is tested in TestStoreMemoryDedup.
    """

    @patch("metatron.infra.automem.requests.post")
    def test_store_succeeds(self, mock_post: MagicMock, client: AutoMemClient) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memory_id": "mem-123", "status": "success"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = client.store_memory(
            content="test content",
            tags=["tag1"],
            memory_type="Context",
            importance=0.8,
            skip_dedup=True,
        )

        assert result == {"memory_id": "mem-123", "status": "success"}
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert call_kwargs.kwargs["json"]["content"] == "test content"
        assert call_kwargs.kwargs["json"]["tags"] == ["tag1"]
        assert call_kwargs.kwargs["json"]["type"] == "Context"
        assert call_kwargs.kwargs["json"]["importance"] == 0.8
        assert call_kwargs.kwargs["json"]["metadata"] == {}

    @patch("metatron.infra.automem.requests.post")
    def test_store_with_metadata(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memory_id": "mem-456"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = client.store_memory(
            content="test",
            tags=[],
            memory_type="Context",
            importance=0.5,
            metadata={"url": "https://example.com"},
            skip_dedup=True,
        )

        assert result is not None
        payload = mock_post.call_args.kwargs["json"]
        assert payload["metadata"] == {"url": "https://example.com"}

    @patch("metatron.infra.automem.requests.post")
    def test_store_sends_to_correct_url(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client.store_memory("c", [], "Context", 0.5, skip_dedup=True)

        url = mock_post.call_args.args[0]
        assert url == "http://localhost:8001/memory"

    @patch("metatron.infra.automem.requests.post")
    def test_store_sends_auth_header(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client.store_memory("c", [], "Context", 0.5, skip_dedup=True)

        headers = mock_post.call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer test-token"

    @patch("metatron.infra.automem.requests.post")
    def test_store_fails_returns_none(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-4: Returns None on failure."""
        mock_post.side_effect = requests.ConnectionError("refused")
        result = client.store_memory("c", [], "Context", 0.5, skip_dedup=True)
        assert result is None

    @patch("metatron.infra.automem.requests.post")
    def test_store_http_error_returns_none(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = requests.HTTPError("500")
        mock_post.return_value = mock_resp

        result = client.store_memory("c", [], "Context", 0.5, skip_dedup=True)
        assert result is None


class TestRecallMemories:
    """REQ-1, REQ-3: recall_memories with response normalization."""

    @patch("metatron.infra.automem.requests.get")
    def test_recall_normalizes_nested_response(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-3: Nested {results: [{memory: {...}, score: 0.9}]} -> flattened."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "test content", "tags": ["tag1"]},
                    "score": 0.9,
                    "id": "mem-1",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("query")

        assert len(result["memories"]) == 1
        mem = result["memories"][0]
        assert mem["content"] == "test content"
        assert mem["score"] == 0.9
        assert mem["id"] == "mem-1"
        assert result["total"] == 1

    @patch("metatron.infra.automem.requests.get")
    def test_recall_normalizes_flat_response(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-3: Flat {memories: [...], count: N} -> normalized."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "memories": [{"content": "flat content"}],
            "count": 1,
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("query")

        assert len(result["memories"]) == 1
        assert result["memories"][0]["content"] == "flat content"
        assert result["total"] == 1

    @patch("metatron.infra.automem.requests.get")
    def test_recall_nested_memory_inherits_id_and_score(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-3: id and score promoted from wrapper to flattened memory."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "c"},
                    "score": 0.7,
                    "id": "ext-id",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("q")
        mem = result["memories"][0]
        assert mem["id"] == "ext-id"
        assert mem["score"] == 0.7

    @patch("metatron.infra.automem.requests.get")
    def test_recall_nested_memory_preserves_own_id(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-3: If memory already has id, don't overwrite."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "c", "id": "inner-id"},
                    "id": "outer-id",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("q")
        assert result["memories"][0]["id"] == "inner-id"

    @patch("metatron.infra.automem.requests.get")
    def test_recall_sends_correct_params(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memories": [], "total": 0}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        client.recall_memories("test query", tags=["tag1", "tag2"], limit=10)

        call_kwargs = mock_get.call_args
        assert call_kwargs.args[0] == "http://localhost:8001/recall"
        params = call_kwargs.kwargs["params"]
        assert params["q"] == "test query"
        assert params["limit"] == 10
        assert params["tags"] == "tag1,tag2"

    @patch("metatron.infra.automem.requests.get")
    def test_recall_no_tags_omits_param(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memories": []}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        client.recall_memories("q")
        params = mock_get.call_args.kwargs["params"]
        assert "tags" not in params

    @patch("metatron.infra.automem.requests.get")
    def test_recall_fails_returns_empty(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """REQ-4: Returns empty on failure."""
        mock_get.side_effect = requests.ConnectionError("refused")
        result = client.recall_memories("q")
        assert result == {"memories": [], "total": 0}

    @patch("metatron.infra.automem.requests.get")
    def test_recall_total_from_count_key(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "memories": [{"content": "a"}, {"content": "b"}],
            "count": 42,
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("q")
        assert result["total"] == 42

    @patch("metatron.infra.automem.requests.get")
    def test_recall_total_fallback_to_len(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "memories": [{"content": "a"}, {"content": "b"}]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.recall_memories("q")
        assert result["total"] == 2


class TestCheckDuplicate:
    """Fuzzy dedup: check_duplicate finds similar existing memories."""

    @patch("metatron.infra.automem.requests.get")
    def test_returns_memory_above_threshold(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "existing content", "tags": ["tag1"]},
                    "score": 0.92,
                    "id": "mem-existing",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.check_duplicate("existing content here", threshold=0.85)
        assert result is not None
        assert result["id"] == "mem-existing"
        assert result["score"] == 0.92

    @patch("metatron.infra.automem.requests.get")
    def test_returns_none_below_threshold(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "different content"},
                    "score": 0.5,
                    "id": "mem-low",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.check_duplicate("some content", threshold=0.85)
        assert result is None

    @patch("metatron.infra.automem.requests.get")
    def test_returns_none_on_empty_results(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memories": []}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.check_duplicate("brand new content")
        assert result is None

    @patch("metatron.infra.automem.requests.get")
    def test_returns_none_on_failure(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """Non-blocking: network errors return None."""
        mock_get.side_effect = requests.ConnectionError("refused")
        result = client.check_duplicate("content")
        assert result is None


class TestStoreMemoryDedup:
    """Dedup-on-write: store_memory checks for duplicates before storing."""

    @patch("metatron.infra.automem.requests.post")
    @patch("metatron.infra.automem.requests.get")
    def test_skips_store_when_duplicate_found(
        self, mock_get: MagicMock, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        # Recall returns a high-scoring match
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {"content": "existing"},
                    "score": 0.95,
                    "id": "mem-dup",
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.store_memory("existing content", ["tag"], "Context", 0.5)

        assert result == {"memory_id": "mem-dup", "status": "duplicate"}
        mock_post.assert_not_called()

    @patch("metatron.infra.automem.requests.post")
    @patch("metatron.infra.automem.requests.get")
    def test_stores_when_no_duplicate(
        self, mock_get: MagicMock, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        # Recall returns low-scoring results
        recall_resp = MagicMock()
        recall_resp.json.return_value = {"memories": []}
        recall_resp.raise_for_status = MagicMock()
        mock_get.return_value = recall_resp

        store_resp = MagicMock()
        store_resp.json.return_value = {"memory_id": "mem-new", "status": "success"}
        store_resp.raise_for_status = MagicMock()
        mock_post.return_value = store_resp

        result = client.store_memory("new content", ["tag"], "Context", 0.5)

        assert result == {"memory_id": "mem-new", "status": "success"}
        mock_post.assert_called_once()

    @patch("metatron.infra.automem.requests.post")
    @patch("metatron.infra.automem.requests.get")
    def test_skip_dedup_bypasses_check(
        self, mock_get: MagicMock, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        store_resp = MagicMock()
        store_resp.json.return_value = {"memory_id": "mem-forced"}
        store_resp.raise_for_status = MagicMock()
        mock_post.return_value = store_resp

        result = client.store_memory(
            "content", ["tag"], "Context", 0.5, skip_dedup=True
        )

        assert result is not None
        mock_get.assert_not_called()
        mock_post.assert_called_once()

    @patch("metatron.infra.automem.requests.post")
    @patch("metatron.infra.automem.requests.get")
    def test_dedup_failure_is_non_blocking(
        self, mock_get: MagicMock, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        """If dedup check fails, store proceeds normally."""
        mock_get.side_effect = requests.ConnectionError("refused")

        store_resp = MagicMock()
        store_resp.json.return_value = {"memory_id": "mem-ok"}
        store_resp.raise_for_status = MagicMock()
        mock_post.return_value = store_resp

        result = client.store_memory("content", ["tag"], "Context", 0.5)

        assert result == {"memory_id": "mem-ok"}
        mock_post.assert_called_once()


class TestStoreShownItems:
    """REQ-1: store_shown_items for cross-digest dedup."""

    @patch("metatron.infra.automem.requests.post")
    def test_stores_multiple_urls(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memory_id": "mem-1"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        urls = [
            {"url": "https://a.com", "source": "Feed A", "category": "tech"},
            {"url": "https://b.com", "source": "Feed B", "category": "news"},
        ]
        results = client.store_shown_items(urls, "2026-03-03")

        assert len(results) == 2
        assert results[0] == "mem-1"
        assert results[1] == "mem-1"
        assert mock_post.call_count == 2

    @patch("metatron.infra.automem.requests.post")
    def test_skips_empty_urls(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        urls = [
            {"url": "", "source": "Feed A"},
            {"source": "Feed B"},
        ]
        results = client.store_shown_items(urls, "2026-03-03")

        assert results == [None, None]
        mock_post.assert_not_called()

    @patch("metatron.infra.automem.requests.post")
    def test_stores_with_correct_tags_and_metadata(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memory_id": "mem-1"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        urls = [{"url": "https://x.com", "source": "Src", "category": "cat"}]
        client.store_shown_items(urls, "2026-03-03")

        payload = mock_post.call_args.kwargs["json"]
        assert payload["content"] == "Shown in digest: https://x.com"
        assert "metatron:digest:shown" in payload["tags"]
        assert "metatron:date:2026-03-03" in payload["tags"]
        assert payload["type"] == "Context"
        assert payload["importance"] == 0.3
        assert payload["metadata"]["url"] == "https://x.com"
        assert payload["metadata"]["digest_date"] == "2026-03-03"

    @patch("metatron.infra.automem.requests.post")
    def test_failed_store_returns_none_in_list(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_post.side_effect = requests.ConnectionError("refused")

        urls = [{"url": "https://x.com"}]
        results = client.store_shown_items(urls, "2026-03-03")
        assert results == [None]


class TestGetShownUrls:
    """REQ-1: get_shown_urls for cross-digest dedup."""

    @patch("metatron.infra.automem.requests.get")
    def test_returns_url_map(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "results": [
                {
                    "memory": {
                        "content": "Shown in digest: https://a.com",
                        "metadata": {"url": "https://a.com", "digest_date": "2026-03-01"},
                    }
                },
                {
                    "memory": {
                        "content": "Shown in digest: https://b.com",
                        "metadata": {"url": "https://b.com", "digest_date": "2026-03-02"},
                    }
                },
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.get_shown_urls()
        assert result == {
            "https://a.com": "2026-03-01",
            "https://b.com": "2026-03-02",
        }

    @patch("metatron.infra.automem.requests.get")
    def test_handles_flat_response(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "memories": [
                {
                    "content": "Shown in digest: https://a.com",
                    "metadata": {"url": "https://a.com", "digest_date": "2026-03-01"},
                }
            ]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.get_shown_urls()
        assert result == {"https://a.com": "2026-03-01"}

    @patch("metatron.infra.automem.requests.get")
    def test_skips_entries_without_url(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "memories": [{"content": "x", "metadata": {}}]
        }
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = client.get_shown_urls()
        assert result == {}

    @patch("metatron.infra.automem.requests.get")
    def test_fails_returns_empty_dict(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        mock_get.side_effect = requests.ConnectionError("refused")
        result = client.get_shown_urls()
        assert result == {}

    @patch("metatron.infra.automem.requests.get")
    def test_sends_correct_query_params(
        self, mock_get: MagicMock, client: AutoMemClient
    ) -> None:
        """ADR-42: get_shown_urls queries both metatron: and sentinel: tags."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"memories": []}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        client.get_shown_urls()

        # Two calls: metatron: first, then sentinel: for legacy compat
        assert mock_get.call_count == 2
        first_params = mock_get.call_args_list[0].kwargs["params"]
        assert first_params["q"] == "shown in digest"
        assert first_params["limit"] == 200
        assert first_params["tags"] == "metatron:digest:shown"
        second_params = mock_get.call_args_list[1].kwargs["params"]
        assert second_params["tags"] == "sentinel:digest:shown"


class TestAssociateMemories:
    """REQ-1: associate_memories wraps POST to /associate."""

    @patch("metatron.infra.automem.requests.post")
    def test_associate_succeeds(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = client.associate_memories("src-1", "tgt-2", "RELATES_TO")
        assert result == {"status": "ok"}

        payload = mock_post.call_args.kwargs["json"]
        assert payload["memory1_id"] == "src-1"
        assert payload["memory2_id"] == "tgt-2"
        assert payload["type"] == "RELATES_TO"

    @patch("metatron.infra.automem.requests.post")
    def test_associate_with_properties(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client.associate_memories("src", "tgt", "LEADS_TO", properties={"strength": 0.9})

        payload = mock_post.call_args.kwargs["json"]
        assert payload["properties"] == {"strength": 0.9}

    @patch("metatron.infra.automem.requests.post")
    def test_associate_no_properties_omitted(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client.associate_memories("src", "tgt", "RELATES_TO")
        payload = mock_post.call_args.kwargs["json"]
        assert "properties" not in payload

    @patch("metatron.infra.automem.requests.post")
    def test_associate_sends_to_correct_url(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_resp = MagicMock()
        mock_resp.json.return_value = {}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client.associate_memories("s", "t", "R")
        url = mock_post.call_args.args[0]
        assert url == "http://localhost:8001/associate"

    @patch("metatron.infra.automem.requests.post")
    def test_associate_fails_returns_none(
        self, mock_post: MagicMock, client: AutoMemClient
    ) -> None:
        mock_post.side_effect = requests.ConnectionError("refused")
        result = client.associate_memories("s", "t", "R")
        assert result is None


class TestCreateAutomemClient:
    """REQ-19: Factory function creates client from config."""

    def test_creates_from_config(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        client = create_automem_client(config)
        assert client.url == "http://localhost:8001"
        assert client.api_token == "test-automem-token"


class TestReExports:
    """REQ-20: Classes re-exported from metatron.infra and metatron."""

    def test_import_from_infra(self) -> None:
        from metatron.infra import AutoMemClient, create_automem_client  # noqa: F401

    def test_import_from_metatron(self) -> None:
        from metatron import AutoMemClient, create_automem_client  # noqa: F401
