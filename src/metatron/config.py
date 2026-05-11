"""Metatron configuration — loaded from ~/.config/metatron/config.toml.

XDG-style config location, stdlib tomllib parsing, no .env files, no required
fields. Sensible defaults so the service runs out of the box; configure the
[llm] section to enable Sonnet-powered cross-outlet dedup, and the [api]
section to set a bearer token.

Resolution order for the config file path:
  1. Explicit path passed to ``from_file``
  2. ``METATRON_CONFIG`` env var (operator override only)
  3. ``$XDG_CONFIG_HOME/metatron/config.toml``
  4. ``~/.config/metatron/config.toml``
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(Exception):
    """Raised when the config file is malformed or unreadable."""


@dataclass(frozen=True)
class ApiConfig:
    """HTTP API settings."""

    host: str = "127.0.0.1"
    port: int = 8765
    api_token: str = ""


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLite path override."""

    path: str = ""


@dataclass(frozen=True)
class LlmConfig:
    """Claude CLI wrapper for the dedup tiebreaker.

    Shells out to the locally-installed `claude` binary, which uses your
    Claude subscription. No API key is needed — the CLI handles auth on
    your behalf. ``enabled`` here flips on the tiebreaker entirely; ``model``
    is passed as ``claude -p --model <model>``.
    """

    enabled: bool = True
    model: str = "sonnet"
    binary: str = "claude"
    # Kill the CLI subprocess only if stdout/stderr have been silent for
    # this many seconds. A productive call is allowed to run as long as
    # it needs — wall-clock timeouts waste tokens on perfectly fine calls.
    idle_timeout_seconds: float = 120.0


@dataclass(frozen=True)
class PollerConfig:
    """Background poller settings."""

    enabled: bool = True
    tick_seconds: int = 60  # how often the loop checks for due feeds
    default_feed_interval_seconds: int = 1800
    feed_timeout_seconds: int = 30


@dataclass(frozen=True)
class MetatronConfig:
    """Immutable configuration loaded from TOML."""

    api: ApiConfig = field(default_factory=ApiConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    poller: PollerConfig = field(default_factory=PollerConfig)
    log_dir: Path = field(default_factory=lambda: Path("logs"))

    @staticmethod
    def default_config_path() -> Path:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else Path.home() / ".config"
        return base / "metatron" / "config.toml"

    @classmethod
    def from_file(cls, path: Path | None = None) -> MetatronConfig:
        """Load config from TOML. If path is None, follow the resolution order.

        Missing file is OK — returns an all-defaults config. Malformed TOML
        raises ConfigError.
        """
        if path is None:
            override = os.environ.get("METATRON_CONFIG")
            path = Path(override) if override else cls.default_config_path()

        if not path.exists():
            return cls()

        try:
            with path.open("rb") as fh:
                data = tomllib.load(fh)
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ConfigError(f"Failed to read {path}: {e}") from e

        return cls._from_dict(data)

    @classmethod
    def _from_dict(cls, data: dict) -> MetatronConfig:
        api_section = data.get("api", {}) or {}
        db_section = data.get("database", {}) or {}
        llm_section = data.get("llm", {}) or {}
        poller_section = data.get("poller", {}) or {}
        logging_section = data.get("logging", {}) or {}

        return cls(
            api=ApiConfig(
                host=str(api_section.get("host", "127.0.0.1")),
                port=int(api_section.get("port", 8765)),
                api_token=str(api_section.get("api_token", "")),
            ),
            database=DatabaseConfig(path=str(db_section.get("path", ""))),
            llm=LlmConfig(
                enabled=bool(llm_section.get("enabled", True)),
                model=str(llm_section.get("model", "sonnet")),
                binary=str(llm_section.get("binary", "claude")),
                idle_timeout_seconds=float(
                    llm_section.get("idle_timeout_seconds", 120.0)
                ),
            ),
            poller=PollerConfig(
                enabled=bool(poller_section.get("enabled", True)),
                tick_seconds=int(poller_section.get("tick_seconds", 60)),
                default_feed_interval_seconds=int(
                    poller_section.get("default_feed_interval_seconds", 1800)
                ),
                feed_timeout_seconds=int(
                    poller_section.get("feed_timeout_seconds", 30)
                ),
            ),
            log_dir=Path(str(logging_section.get("dir", "logs"))),
        )


DEFAULT_CONFIG_TEMPLATE = """\
# Metatron configuration
# Location: ~/.config/metatron/config.toml
# Override with METATRON_CONFIG=/path/to/config.toml

[api]
# HTTP server bind. Default 127.0.0.1 (localhost-only).
host = "127.0.0.1"
port = 8765
# Bearer token clients must present. Leave empty to disable auth (dev only).
api_token = ""

[database]
# Override the default SQLite path. Empty = ~/.local/share/metatron/metatron.db
path = ""

[llm]
# Cross-outlet dedup tiebreaker via the local `claude` CLI (Claude Code).
# Uses your Claude subscription — no API key needed. Set enabled = false
# to skip the tiebreaker entirely (cheaper, but cross-outlet duplicates
# with different headlines will leak through).
enabled = true
model = "sonnet"
binary = "claude"
# Kill the CLI subprocess only if stdout has been silent this long.
# A productive call is never killed on wall-clock alone.
idle_timeout_seconds = 120.0

[poller]
# Background polling. Disable to fetch only on-demand via /refresh.
enabled = true
# How often the loop wakes up to check for due feeds.
tick_seconds = 60
# Default polling interval per feed (overridable per feed).
default_feed_interval_seconds = 1800
# Per-feed HTTP timeout when polling.
feed_timeout_seconds = 30

[logging]
dir = "logs"
"""
