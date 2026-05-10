"""CLI surface tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from metatron.cli import main


class TestConfigSubcommand:
    def test_init_writes_starter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "config.toml"
        monkeypatch.setenv("METATRON_CONFIG", str(target))
        assert main(["config", "init"]) == 0
        assert target.exists()
        assert "[api]" in target.read_text(encoding="utf-8")

    def test_init_refuses_overwrite(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "config.toml"
        target.write_text("existing=1\n", encoding="utf-8")
        monkeypatch.setenv("METATRON_CONFIG", str(target))
        assert main(["config", "init"]) == 1
        assert target.read_text(encoding="utf-8") == "existing=1\n"

    def test_show_reports_path(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        target = tmp_path / "config.toml"
        monkeypatch.setenv("METATRON_CONFIG", str(target))
        main(["config", "show"])
        out = capsys.readouterr().out
        assert str(target) in out
        assert "LLM tiebreaker" in out


class TestSeedFeeds:
    def test_seed_creates_project_and_feeds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        config_path = tmp_path / "config.toml"
        config_path.write_text(
            f'[database]\npath = "{(tmp_path / "metatron.db").as_posix()}"\n',
            encoding="utf-8",
        )
        feeds_path = tmp_path / "feeds.json"
        feeds_path.write_text(
            json.dumps(
                {
                    "feeds": [
                        {"url": "https://a/rss", "name": "A", "category": "tech"},
                        {"url": "https://b/rss", "name": "B"},
                    ]
                }
            ),
            encoding="utf-8",
        )

        monkeypatch.setenv("METATRON_CONFIG", str(config_path))
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
        rc = main(["seed-feeds", "matt", str(feeds_path)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Added:   2" in out

        # Re-seeding into the same project succeeds and skips duplicates.
        rc = main(["seed-feeds", "matt", str(feeds_path)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "Skipped: 2" in out


class TestNoArgs:
    def test_no_args_prints_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        main([])
        captured = capsys.readouterr()
        assert "usage:" in captured.out.lower()
