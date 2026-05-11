"""Config loader tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from metatron.config import (
    ApiConfig,
    ConfigError,
    DatabaseConfig,
    LlmConfig,
    MetatronConfig,
    PollerConfig,
)


def _write(tmp_path: Path, contents: str) -> Path:
    p = tmp_path / "config.toml"
    p.write_text(contents, encoding="utf-8")
    return p


class TestDefaults:
    def test_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        config = MetatronConfig.from_file(tmp_path / "missing.toml")
        assert config.api == ApiConfig()
        assert config.database == DatabaseConfig()
        assert config.llm == LlmConfig()
        assert config.poller == PollerConfig()


class TestSections:
    def test_api_section(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            """
            [api]
            host = "0.0.0.0"
            port = 9000
            api_token = "tok"
            """,
        )
        config = MetatronConfig.from_file(path)
        assert config.api.host == "0.0.0.0"
        assert config.api.port == 9000
        assert config.api.api_token == "tok"

    def test_database_section(self, tmp_path: Path) -> None:
        path = _write(tmp_path, '[database]\npath = "/tmp/x.db"\n')
        assert MetatronConfig.from_file(path).database.path == "/tmp/x.db"

    def test_llm_section(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            """
            [llm]
            enabled = false
            model = "opus"
            binary = "/usr/local/bin/claude"
            idle_timeout_seconds = 30.0
            """,
        )
        config = MetatronConfig.from_file(path)
        assert config.llm.enabled is False
        assert config.llm.model == "opus"
        assert config.llm.binary == "/usr/local/bin/claude"
        assert config.llm.idle_timeout_seconds == 30.0

    def test_poller_section(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            """
            [poller]
            enabled = false
            tick_seconds = 30
            default_feed_interval_seconds = 600
            feed_timeout_seconds = 15
            """,
        )
        config = MetatronConfig.from_file(path)
        assert config.poller.enabled is False
        assert config.poller.tick_seconds == 30
        assert config.poller.default_feed_interval_seconds == 600
        assert config.poller.feed_timeout_seconds == 15


class TestResolution:
    def test_env_var_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        p = _write(tmp_path, "[api]\nport = 1234\n")
        monkeypatch.setenv("METATRON_CONFIG", str(p))
        assert MetatronConfig.from_file().api.port == 1234

    def test_xdg_default_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("XDG_CONFIG_HOME", "/x")
        assert MetatronConfig.default_config_path() == Path("/x/metatron/config.toml")

    def test_home_default_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        assert MetatronConfig.default_config_path() == (
            Path.home() / ".config" / "metatron" / "config.toml"
        )


class TestMalformed:
    def test_bad_toml_raises(self, tmp_path: Path) -> None:
        p = _write(tmp_path, "this = is = not = valid")
        with pytest.raises(ConfigError, match=str(p)):
            MetatronConfig.from_file(p)


class TestImmutability:
    def test_frozen(self) -> None:
        config = MetatronConfig()
        with pytest.raises(AttributeError):
            config.api = ApiConfig()  # type: ignore[misc]
