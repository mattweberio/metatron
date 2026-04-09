"""Shared fixtures for metatron tests."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest


REQUIRED_ENV_VARS = {
    "CLAUDE_CLI_PATH": "/usr/bin/claude",
    "SLACK_BOT_TOKEN": "slack-token-placeholder",
    "AUTOMEM_URL": "http://localhost:8001",
    "AUTOMEM_API_TOKEN": "test-automem-token",
}

ALL_OPTIONAL_VARS = (
    "SLACK_CHANNEL_ID",
    "SLACK_CHANNEL_REFLECTIONS",
    "SLACK_CHANNEL_DIGEST",
    "SLACK_CHANNEL_IDEAS",
    "SLACK_CHANNEL_LEARN",
    "FEED_TIMEOUT_SECONDS",
    "MAX_ARTICLES_PER_FEED",
    "MAX_DIGEST_ITEMS",
    "FILTER_HOURS",
    "CLAUDE_TIMEOUT_SECONDS",
    "GITHUB_USERNAME",
    "GITHUB_ACTIVE_DAYS",
    "LOG_DIR",
)


@pytest.fixture(autouse=True)
def _no_dotenv() -> None:
    """Prevent load_dotenv from loading the real .env file in tests."""
    with patch("metatron.config.load_dotenv"):
        yield  # type: ignore[func-returns-value]


@pytest.fixture()
def env_with_required(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Set all required env vars and return the mapping."""
    for key, value in REQUIRED_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    return dict(REQUIRED_ENV_VARS)


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all Metatron-related env vars."""
    for key in list(os.environ):
        if key in REQUIRED_ENV_VARS or key in ALL_OPTIONAL_VARS:
            monkeypatch.delenv(key, raising=False)
