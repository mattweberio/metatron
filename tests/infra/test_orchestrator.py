"""Tests for orchestrator event emission."""

from __future__ import annotations

import os
from unittest.mock import patch, MagicMock

import pytest

from metatron.infra.orchestrator import emit_pipeline_event


class TestEmitPipelineEvent:
    """Tests for emit_pipeline_event."""

    @patch("metatron.infra.orchestrator.requests.post")
    def test_emits_success_event(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        result = emit_pipeline_event("digest", success=True)
        assert result is True
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        body = call_kwargs.kwargs["json"]
        assert body["type"] == "pipeline-complete"
        assert body["source"] == "metatron:digest"
        assert body["depth"] == 0
        assert "traceId" in body

    @patch("metatron.infra.orchestrator.requests.post")
    def test_emits_failure_event(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        result = emit_pipeline_event("learn", success=False)
        assert result is True
        body = mock_post.call_args.kwargs["json"]
        assert body["type"] == "pipeline-failed"
        assert body["source"] == "metatron:learn"

    @patch("metatron.infra.orchestrator.requests.post")
    def test_includes_payload(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        emit_pipeline_event(
            "meta-reflect",
            success=True,
            payload={"has_proposal": True},
        )
        body = mock_post.call_args.kwargs["json"]
        assert body["payload"] == {"has_proposal": True}

    @patch("metatron.infra.orchestrator.requests.post")
    def test_returns_false_on_rejection(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=429, text="rate limited")
        result = emit_pipeline_event("digest", success=True)
        assert result is False

    @patch("metatron.infra.orchestrator.requests.post")
    def test_returns_false_on_connection_error(self, mock_post: MagicMock) -> None:
        mock_post.side_effect = ConnectionError("refused")
        result = emit_pipeline_event("digest", success=True)
        assert result is False

    @patch("metatron.infra.orchestrator.requests.post")
    def test_sends_auth_header_when_token_set(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        with patch.dict(os.environ, {"ORCHESTRATOR_TOKEN": "test-token"}):
            emit_pipeline_event("digest", success=True)
        headers = mock_post.call_args.kwargs["headers"]
        assert headers["Authorization"] == "Bearer test-token"

    @patch("metatron.infra.orchestrator.requests.post")
    def test_no_auth_header_when_no_token(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ORCHESTRATOR_TOKEN", None)
            emit_pipeline_event("digest", success=True)
        headers = mock_post.call_args.kwargs["headers"]
        assert "Authorization" not in headers

    @patch("metatron.infra.orchestrator.requests.post")
    def test_default_payload_is_empty_dict(self, mock_post: MagicMock) -> None:
        mock_post.return_value = MagicMock(status_code=202)
        emit_pipeline_event("checkin", success=True)
        body = mock_post.call_args.kwargs["json"]
        assert body["payload"] == {}
