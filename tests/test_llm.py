"""Tests for the BatchJudge (Claude CLI batched clustering)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from metatron.llm import (
    BatchJudge,
    ClusterItem,
    _parse_cli_output,
    _parse_groups,
)


def _stub_script(tmp_path: Path, body: str) -> Path:
    """Write a small Python script that masquerades as the `claude` binary.

    The script receives the same flags the real CLI does and writes to
    stdout/stderr/exit. Returning a real subprocess lets the streaming-pipe
    logic in BatchJudge be exercised end-to-end without mocking it.
    """
    path = tmp_path / "claude"
    contents = f"#!{sys.executable}\nimport sys, time\n{body}\n"
    path.write_text(contents)
    path.chmod(0o755)
    return path


class TestParseGroups:
    def test_clean_groups(self) -> None:
        result = _parse_groups('{"groups": [["a","b"], ["c","d","e"]]}')
        assert len(result) == 2
        assert result[0].ref_ids == ["a", "b"]
        assert result[1].ref_ids == ["c", "d", "e"]

    def test_empty_groups(self) -> None:
        assert _parse_groups('{"groups": []}') == []

    def test_drops_singleton_groups(self) -> None:
        assert _parse_groups('{"groups": [["x"]]}') == []

    def test_prose_around_json(self) -> None:
        result = _parse_groups('Sure! Here you go: {"groups": [["a","b"]]} and bye.')
        assert len(result) == 1
        assert result[0].ref_ids == ["a", "b"]

    def test_bad_json_returns_empty(self) -> None:
        assert _parse_groups("{not json}") == []

    def test_empty_returns_empty(self) -> None:
        assert _parse_groups("") == []


class TestParseCliOutput:
    def test_success_envelope(self) -> None:
        envelope = {
            "is_error": False,
            "result": '{"groups": [["a","b"]]}',
        }
        result = _parse_cli_output(json.dumps(envelope))
        assert len(result) == 1
        assert result[0].ref_ids == ["a", "b"]

    def test_error_envelope_returns_empty(self) -> None:
        envelope = {"is_error": True, "result": "Not logged in"}
        assert _parse_cli_output(json.dumps(envelope)) == []

    def test_empty_stdout_returns_empty(self) -> None:
        assert _parse_cli_output("") == []


def _items() -> list[ClusterItem]:
    return [
        ClusterItem(ref_id="A", title="Apple announces X", summary="x", source="A"),
        ClusterItem(ref_id="B", title="Apple unveils X", summary="x", source="B"),
        ClusterItem(ref_id="C", title="Google does Y", summary="y", source="C"),
    ]


class TestBatchJudge:
    def test_disabled_when_binary_missing(self) -> None:
        judge = BatchJudge(binary="/nonexistent/claude")
        assert judge.enabled is False
        assert judge.cluster(_items()) == []

    def test_enabled_when_binary_present(self) -> None:
        # The test environment has `claude` on PATH.
        assert BatchJudge().enabled is True

    def test_short_inputs_skip_call(self) -> None:
        judge = BatchJudge()
        with patch("metatron.llm.subprocess.Popen") as mock_popen:
            judge.cluster([])
            judge.cluster([ClusterItem(ref_id="A", title="t", summary="s", source="x")])
        mock_popen.assert_not_called()

    def test_cluster_parses_groups_on_success(self, tmp_path: Path) -> None:
        envelope = json.dumps(
            {"is_error": False, "result": '{"groups": [["A","B"]]}'}
        )
        stub = _stub_script(
            tmp_path,
            f"sys.stdout.write({envelope!r}); sys.exit(0)",
        )
        judge = BatchJudge(binary=str(stub))
        groups = judge.cluster(_items())
        assert len(groups) == 1
        assert groups[0].ref_ids == ["A", "B"]

    def test_cluster_returns_empty_on_idle(self, tmp_path: Path) -> None:
        # Sleep longer than idle_timeout without writing anything.
        stub = _stub_script(
            tmp_path,
            "time.sleep(5); sys.stdout.write('never'); sys.exit(0)",
        )
        judge = BatchJudge(binary=str(stub), idle_timeout=0.5)
        assert judge.cluster(_items()) == []

    def test_cluster_survives_slow_but_productive_call(self, tmp_path: Path) -> None:
        # Drip output across multiple ticks longer than idle_timeout.
        # Each chunk resets the idle clock, so the call must succeed.
        envelope = json.dumps(
            {"is_error": False, "result": '{"groups": [["A","B"]]}'}
        )
        stub = _stub_script(
            tmp_path,
            f"out = {envelope!r}\n"
            "for ch in out:\n"
            "    sys.stdout.write(ch); sys.stdout.flush(); time.sleep(0.05)\n"
            "sys.exit(0)",
        )
        # idle_timeout below total runtime; per-byte cadence is below it.
        judge = BatchJudge(binary=str(stub), idle_timeout=0.5)
        groups = judge.cluster(_items())
        assert len(groups) == 1
        assert groups[0].ref_ids == ["A", "B"]

    def test_cluster_returns_empty_on_nonzero_exit(self, tmp_path: Path) -> None:
        stub = _stub_script(
            tmp_path,
            "sys.stderr.write('boom'); sys.exit(1)",
        )
        judge = BatchJudge(binary=str(stub))
        assert judge.cluster(_items()) == []

    def test_cluster_returns_empty_when_binary_disappears(self) -> None:
        judge = BatchJudge(binary="claude")
        with patch("metatron.llm.subprocess.Popen", side_effect=FileNotFoundError):
            assert judge.cluster(_items()) == []
