"""Metatron configuration — validated dataclass loaded from environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""

    def __init__(self, missing_vars: list[str]) -> None:
        self.missing_vars = missing_vars
        vars_str = ", ".join(missing_vars)
        super().__init__(f"Missing required environment variables: {vars_str}")


_REQUIRED_VARS = [
    "CLAUDE_CLI_PATH",
    "SLACK_BOT_TOKEN",
    "AUTOMEM_URL",
    "AUTOMEM_API_TOKEN",
]


@dataclass(frozen=True)
class SlackChannelConfig:
    """Channel IDs for routing Slack messages by category."""

    reflections: str = ""  # SLACK_CHANNEL_REFLECTIONS
    digest: str = ""  # SLACK_CHANNEL_DIGEST
    ideas: str = ""  # SLACK_CHANNEL_IDEAS
    learn: str = ""  # SLACK_CHANNEL_LEARN
    default: str = ""  # SLACK_CHANNEL_ID (fallback)

    def get(self, key: str) -> str:
        """Return channel ID for key, falling back to default if empty."""
        return getattr(self, key) or self.default


@dataclass(frozen=True)
class MetatronConfig:
    """Immutable configuration loaded from environment variables."""

    # Required
    claude_cli_path: str
    slack_bot_token: str
    automem_url: str
    automem_api_token: str

    # Optional with defaults
    slack_channel_id: str = ""
    feed_timeout_seconds: int = 30
    max_articles_per_feed: int = 10
    max_digest_items: int = 12
    filter_hours: int = 8
    claude_timeout_seconds: int = 300
    github_username: str = ""
    github_active_days: int = 30
    log_dir: Path = field(default_factory=lambda: Path("logs"))

    # Channel routing (SLACK-27)
    slack_channels: SlackChannelConfig = field(default_factory=SlackChannelConfig)

    @classmethod
    def from_env(cls) -> MetatronConfig:
        """Load config from environment variables.

        Loads .env from the metatron package root (two levels up from this file)
        so config works regardless of CWD (cron, systemd, etc.).
        Raises ConfigError listing every missing required variable at once.
        """
        package_root = Path(__file__).resolve().parent.parent.parent
        load_dotenv(package_root / ".env")

        missing = [v for v in _REQUIRED_VARS if not os.environ.get(v)]
        if missing:
            raise ConfigError(missing)

        return cls(
            claude_cli_path=os.environ["CLAUDE_CLI_PATH"],
            slack_bot_token=os.environ["SLACK_BOT_TOKEN"],
            automem_url=os.environ["AUTOMEM_URL"],
            automem_api_token=os.environ["AUTOMEM_API_TOKEN"],
            slack_channel_id=os.environ.get("SLACK_CHANNEL_ID", ""),
            feed_timeout_seconds=int(os.environ.get("FEED_TIMEOUT_SECONDS", "30")),
            max_articles_per_feed=int(os.environ.get("MAX_ARTICLES_PER_FEED", "10")),
            max_digest_items=int(os.environ.get("MAX_DIGEST_ITEMS", "12")),
            filter_hours=int(os.environ.get("FILTER_HOURS", "8")),
            claude_timeout_seconds=int(os.environ.get("CLAUDE_TIMEOUT_SECONDS", "300")),
            github_username=os.environ.get("GITHUB_USERNAME", ""),
            github_active_days=int(os.environ.get("GITHUB_ACTIVE_DAYS", "30")),
            log_dir=Path(os.environ.get("LOG_DIR", "logs")),
            slack_channels=SlackChannelConfig(
                reflections=os.environ.get("SLACK_CHANNEL_REFLECTIONS", ""),
                digest=os.environ.get("SLACK_CHANNEL_DIGEST", ""),
                ideas=os.environ.get("SLACK_CHANNEL_IDEAS", ""),
                learn=os.environ.get("SLACK_CHANNEL_LEARN", ""),
                default=os.environ.get("SLACK_CHANNEL_ID", ""),
            ),
        )
