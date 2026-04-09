"""Tests for CLI dispatch — REQ-7, REQ-8, REQ-9, REQ-10."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from metatron.cli import main
from metatron.config import ConfigError, MetatronConfig


@pytest.fixture()
def mock_config(env_with_required: dict[str, str]) -> MetatronConfig:
    """Return a real config loaded from test env vars."""
    return MetatronConfig.from_env()


class TestCliDispatch:
    """REQ-7, REQ-8: CLI parses args and dispatches to correct pipeline."""

    def test_prepare_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.pipelines.digest import PrepareResult

        with patch("metatron.cli.run_prepare", return_value=PrepareResult()) as mock_run:
            main(["--prepare"])
            mock_run.assert_called_once()

    def test_prepare_checkin_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.pipelines.checkin import CheckinPrepareResult

        with patch("metatron.cli.build_checkin_context", return_value=CheckinPrepareResult()) as mock_run:
            main(["--prepare-checkin"])
            mock_run.assert_called_once()

    def test_learn_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.pipelines.learn import LearnPrepareResult

        with patch("metatron.cli.build_learn_context", return_value=LearnPrepareResult()) as mock_run:
            main(["--prepare-learn"])
            mock_run.assert_called_once()

    def test_github_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        with patch("metatron.cli.run_github_scan") as mock_run:
            main(["--github"])
            mock_run.assert_called_once()

    def test_prepare_meta_reflect_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.pipelines.meta_reflect import MetaReflectPrepareResult

        with patch("metatron.cli.build_meta_reflection_context", return_value=MetaReflectPrepareResult()) as mock_run:
            main(["--prepare-meta-reflect"])
            mock_run.assert_called_once()

    def test_self_audit_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.pipelines.self_audit import SelfAuditPrepareResult

        with patch("metatron.cli.build_audit_context", return_value=SelfAuditPrepareResult()) as mock_run:
            main(["--prepare-audit"])
            mock_run.assert_called_once()

    def test_feedback_analysis_dispatch(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        with patch("metatron.cli.run_feedback_analysis") as mock_run:
            main(["--feedback-analysis"])
            mock_run.assert_called_once()
            _, kwargs = mock_run.call_args
            assert "known_sources" in kwargs
            assert isinstance(kwargs["known_sources"], list)


class TestGetFeeds:
    """Feed loading from feeds.json with fallback."""

    def test_loads_from_feeds_json(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.cli import _get_feeds
        with patch("metatron.cli.load_feeds", return_value=[
            {"name": "Test", "category": "tech", "enabled": True},
            {"name": "Disabled", "category": "dev", "enabled": False},
        ]):
            feeds = _get_feeds()
            assert len(feeds) == 1  # only enabled feeds
            assert feeds[0]["name"] == "Test"

    def test_fallback_on_empty_feeds_json(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.cli import _FALLBACK_FEEDS, _get_feeds
        with patch("metatron.cli.load_feeds", return_value=[]):
            feeds = _get_feeds()
            assert feeds == _FALLBACK_FEEDS

    def test_all_enabled_by_default(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        from metatron.cli import _get_feeds
        with patch("metatron.cli.load_feeds", return_value=[
            {"name": "NoFlag", "category": "tech"},  # no "enabled" key
        ]):
            feeds = _get_feeds()
            assert len(feeds) == 1  # defaults to enabled


class TestCliConfigLoading:
    """REQ-9: Config loaded once. REQ-10: ConfigError exits cleanly."""

    def test_config_loaded_once(
        self, clean_env: None, env_with_required: dict[str, str]
    ) -> None:
        """from_env is called exactly once per CLI invocation."""
        from metatron.pipelines.learn import LearnPrepareResult

        with (
            patch("metatron.cli.MetatronConfig.from_env", wraps=MetatronConfig.from_env) as spy,
            patch("metatron.cli.build_learn_context", return_value=LearnPrepareResult()),
        ):
            main(["--prepare-learn"])
            spy.assert_called_once()

    def test_config_error_exits(self, clean_env: None) -> None:
        """Missing config prints error to stderr and exits with code 1."""
        with pytest.raises(SystemExit) as exc_info:
            main(["--prepare-learn"])
        assert exc_info.value.code == 1


class TestCliNoArgs:
    """CLI with no arguments prints help (no crash, no config load)."""

    def test_no_args_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        main([])
        captured = capsys.readouterr()
        assert "usage:" in captured.out.lower() or "metatron" in captured.out.lower()
