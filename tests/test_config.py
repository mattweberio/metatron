"""Tests for MetatronConfig and SlackChannelConfig."""

from __future__ import annotations

from pathlib import Path

import pytest

from metatron.config import ConfigError, MetatronConfig, SlackChannelConfig


class TestFromEnvHappyPath:
    """REQ-3: MetatronConfig loads all config from environment."""

    def test_from_env_all_required_set(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        config = MetatronConfig.from_env()
        assert config.claude_cli_path == "/usr/bin/claude"
        assert config.slack_bot_token == "slack-token-placeholder"
        assert config.automem_url == "http://localhost:8001"
        assert config.automem_api_token == "test-automem-token"

    def test_from_env_optional_overrides(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("SLACK_CHANNEL_ID", "C123")
        monkeypatch.setenv("FILTER_HOURS", "24")
        monkeypatch.setenv("GITHUB_USERNAME", "testuser")
        config = MetatronConfig.from_env()
        assert config.slack_channel_id == "C123"
        assert config.filter_hours == 24
        assert config.github_username == "testuser"


class TestFromEnvDefaults:
    """REQ-5: Optional fields have sensible defaults."""

    def test_from_env_defaults(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        config = MetatronConfig.from_env()
        assert config.slack_channel_id == ""
        assert config.feed_timeout_seconds == 30
        assert config.max_articles_per_feed == 10
        assert config.max_digest_items == 12
        assert config.filter_hours == 8
        assert config.claude_timeout_seconds == 300
        assert config.github_username == ""
        assert config.github_active_days == 30
        assert config.log_dir == Path("logs")

    def test_slack_channels_default_empty(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        """REQ-1: slack_channels defaults to empty SlackChannelConfig."""
        config = MetatronConfig.from_env()
        assert isinstance(config.slack_channels, SlackChannelConfig)
        assert config.slack_channels.reflections == ""
        assert config.slack_channels.digest == ""
        assert config.slack_channels.ideas == ""
        assert config.slack_channels.learn == ""
        assert config.slack_channels.default == ""


class TestFromEnvMissingRequired:
    """REQ-4, REQ-13: ConfigError raised for missing required vars."""

    def test_from_env_missing_single_var(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing one var raises ConfigError naming that var."""
        monkeypatch.setenv("CLAUDE_CLI_PATH", "/usr/bin/claude")
        monkeypatch.setenv("AUTOMEM_URL", "http://localhost:8001")
        monkeypatch.setenv("AUTOMEM_API_TOKEN", "token")
        # SLACK_BOT_TOKEN deliberately missing

        with pytest.raises(ConfigError, match="SLACK_BOT_TOKEN"):
            MetatronConfig.from_env()

    def test_from_env_missing_multiple_vars(self, clean_env: None) -> None:
        """All missing required vars listed in a single ConfigError."""
        with pytest.raises(ConfigError) as exc_info:
            MetatronConfig.from_env()

        err = exc_info.value
        assert "CLAUDE_CLI_PATH" in str(err)
        assert "SLACK_BOT_TOKEN" in str(err)
        assert "AUTOMEM_URL" in str(err)
        assert "AUTOMEM_API_TOKEN" in str(err)
        assert len(err.missing_vars) == 4

    def test_from_env_empty_string_counts_as_missing(
        self, clean_env: None, env_with_required: dict[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An empty string for a required var is treated as missing."""
        monkeypatch.setenv("SLACK_BOT_TOKEN", "")
        with pytest.raises(ConfigError, match="SLACK_BOT_TOKEN"):
            MetatronConfig.from_env()


class TestConfigImmutability:
    """MetatronConfig is frozen — mutation raises FrozenInstanceError."""

    def test_frozen(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        config = MetatronConfig.from_env()
        with pytest.raises(AttributeError):
            config.filter_hours = 99  # type: ignore[misc]


class TestSlackChannelConfig:
    """REQ-1, REQ-2: SlackChannelConfig dataclass with get() fallback."""

    def test_get_returns_field_when_set(self) -> None:
        """REQ-2: get() returns the field value when non-empty."""
        channels = SlackChannelConfig(reflections="C-REFL", default="C-DEF")
        assert channels.get("reflections") == "C-REFL"

    def test_get_falls_back_to_default_when_empty(self) -> None:
        """REQ-2: get() returns default when field is empty string."""
        channels = SlackChannelConfig(default="C-DEF")
        assert channels.get("reflections") == "C-DEF"
        assert channels.get("digest") == "C-DEF"
        assert channels.get("ideas") == "C-DEF"
        assert channels.get("learn") == "C-DEF"

    def test_get_returns_empty_when_both_empty(self) -> None:
        """REQ-2: get() returns empty string when both field and default are empty."""
        channels = SlackChannelConfig()
        assert channels.get("reflections") == ""

    def test_get_invalid_key_raises_attribute_error(self) -> None:
        """get() raises AttributeError for unknown keys."""
        channels = SlackChannelConfig()
        with pytest.raises(AttributeError):
            channels.get("nonexistent")

    def test_frozen(self) -> None:
        """SlackChannelConfig is immutable."""
        channels = SlackChannelConfig(reflections="C-REFL")
        with pytest.raises(AttributeError):
            channels.reflections = "C-OTHER"  # type: ignore[misc]

    def test_all_fields_default_empty(self) -> None:
        """REQ-1: All fields default to empty string."""
        channels = SlackChannelConfig()
        assert channels.reflections == ""
        assert channels.digest == ""
        assert channels.ideas == ""
        assert channels.learn == ""
        assert channels.default == ""


class TestFromEnvSlackChannels:
    """REQ-3, REQ-4: from_env() populates slack_channels from env vars."""

    def test_all_channel_vars_set(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """REQ-3: All SLACK_CHANNEL_* env vars populate SlackChannelConfig."""
        monkeypatch.setenv("SLACK_CHANNEL_REFLECTIONS", "C-REFL")
        monkeypatch.setenv("SLACK_CHANNEL_DIGEST", "C-DIG")
        monkeypatch.setenv("SLACK_CHANNEL_IDEAS", "C-IDEAS")
        monkeypatch.setenv("SLACK_CHANNEL_LEARN", "C-LEARN")
        monkeypatch.setenv("SLACK_CHANNEL_ID", "C-DEFAULT")
        config = MetatronConfig.from_env()
        assert config.slack_channels.reflections == "C-REFL"
        assert config.slack_channels.digest == "C-DIG"
        assert config.slack_channels.ideas == "C-IDEAS"
        assert config.slack_channels.learn == "C-LEARN"
        assert config.slack_channels.default == "C-DEFAULT"
        assert config.slack_channels.get("reflections") == "C-REFL"

    def test_channel_var_empty_falls_back(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """REQ-4: Missing channel vars fall back to default."""
        monkeypatch.setenv("SLACK_CHANNEL_ID", "C-DEFAULT")
        config = MetatronConfig.from_env()
        assert config.slack_channels.get("reflections") == "C-DEFAULT"
        assert config.slack_channels.get("digest") == "C-DEFAULT"

    def test_no_channel_vars_set(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        """REQ-4: No channel vars results in empty strings throughout."""
        config = MetatronConfig.from_env()
        assert config.slack_channels.default == ""
        assert config.slack_channels.get("reflections") == ""
