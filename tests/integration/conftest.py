"""Shared fixtures for Metatron integration tests."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from metatron.config import MetatronConfig, SlackChannelConfig
from metatron.models import FeedItem


def _make_config(
    channels: SlackChannelConfig,
    slack_channel_id: str = "C-DEFAULT",
) -> MetatronConfig:
    """Build a MetatronConfig with custom channel routing."""
    return MetatronConfig(
        claude_cli_path="/usr/bin/claude",
        slack_bot_token="slack-token-placeholder",
        automem_url="http://localhost:8001",
        automem_api_token="test-automem-token",
        slack_channel_id=slack_channel_id,
        slack_channels=channels,
    )


@pytest.fixture()
def all_channels_config() -> MetatronConfig:
    """Config with all per-content channel env vars set to distinct values."""
    return _make_config(
        channels=SlackChannelConfig(
            reflections="C-REFLECT",
            digest="C-DIGEST",
            ideas="C-IDEAS",
            learn="C-LEARN",
            default="C-DEFAULT",
        ),
        slack_channel_id="C-DEFAULT",
    )


@pytest.fixture()
def default_only_config() -> MetatronConfig:
    """Config with no per-content channels — everything falls back to default."""
    return _make_config(
        channels=SlackChannelConfig(
            reflections="",
            digest="",
            ideas="",
            learn="",
            default="C-DM",
        ),
        slack_channel_id="C-DM",
    )


@pytest.fixture()
def digest_only_config() -> MetatronConfig:
    """Config with only digest channel set — others fall back to default."""
    return _make_config(
        channels=SlackChannelConfig(
            reflections="",
            digest="C-DIGEST",
            ideas="",
            learn="",
            default="C-DM",
        ),
        slack_channel_id="C-DM",
    )


@pytest.fixture()
def mock_slack() -> MagicMock:
    """Slack client mock that succeeds on all calls."""
    slack = MagicMock()
    slack.post_message.return_value = {"ok": True}
    return slack


@pytest.fixture()
def mock_automem() -> MagicMock:
    """AutoMem client mock with empty but valid returns."""
    automem = MagicMock()
    automem.get_shown_urls.return_value = {}
    automem.recall_memories.return_value = {"memories": [], "total": 0}
    automem.store_shown_items.return_value = ["id1", "id2", "id3"]
    automem.store_memory.return_value = {"memory_id": "test"}
    return automem


@pytest.fixture()
def mock_claude_curation() -> MagicMock:
    """Claude client that returns valid curation JSON."""
    claude = MagicMock()
    curation = {
        "items": [
            {
                "title": f"Article {i}",
                "url": f"https://example.com/{i}",
                "summary": f"Summary {i}",
                "category": "tech",
                "source": "Test",
                "interest_score": 0.8,
                "tags": ["ai"],
            }
            for i in range(3)
        ],
        "project_ideas": [
            {
                "title": "Test Idea",
                "description": "A test project idea",
                "category": "tech",
                "inspired_by": "Article 0",
                "tags": ["ai"],
                "complexity": "medium",
            }
        ],
        "reflection": "Interesting developments in tech today",
        "curation_context": "Focused on AI",
    }
    # invoke() is called for curation and also for deep reflection
    claude.invoke.return_value = json.dumps(curation)
    return claude


@pytest.fixture()
def mock_fetcher() -> MagicMock:
    """Feed fetcher that returns one recent item."""
    fetcher = MagicMock()
    fetcher.fetch_all_feeds.return_value = [
        FeedItem(
            title="Test Article",
            url="https://example.com/1",
            summary="Test summary",
            source="TestFeed",
            category="tech",
            published=datetime.now(timezone.utc).replace(tzinfo=None),
        )
    ]
    return fetcher
