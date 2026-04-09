"""Tests for the lightweight Haiku caller."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

from metatron.infra.haiku import ask_haiku


class TestAskHaiku:
    """ask_haiku spawns claude CLI and returns text."""

    @patch("metatron.infra.haiku.subprocess.run")
    def test_returns_output_on_success(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="These two articles are about the same story.",
            stderr="",
        )
        result = ask_haiku("Are these the same?")
        assert result == "These two articles are about the same story."
        mock_run.assert_called_once()
        args = mock_run.call_args
        assert args[0][0] == ["/usr/bin/claude", "-p", "--model", "haiku"]
        assert args[1]["input"] == "Are these the same?"

    @patch("metatron.infra.haiku.subprocess.run")
    def test_returns_none_on_nonzero_exit(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        assert ask_haiku("test") is None

    @patch("metatron.infra.haiku.subprocess.run")
    def test_returns_none_on_empty_output(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
        assert ask_haiku("test") is None

    @patch("metatron.infra.haiku.subprocess.run")
    def test_returns_none_on_timeout(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="claude", timeout=30)
        assert ask_haiku("test") is None

    @patch("metatron.infra.haiku.subprocess.run")
    def test_returns_none_on_spawn_error(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = FileNotFoundError("claude not found")
        assert ask_haiku("test") is None

    @patch("metatron.infra.haiku.subprocess.run")
    def test_strips_whitespace(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout="  yes  \n", stderr="")
        assert ask_haiku("test") == "yes"

    @patch("metatron.infra.haiku.subprocess.run")
    def test_unsets_claudecode_env(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
        ask_haiku("test")
        call_env = mock_run.call_args[1]["env"]
        assert "CLAUDECODE" not in call_env
