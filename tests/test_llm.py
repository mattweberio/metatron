"""Tests for the SameStoryJudge wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from metatron.llm import JudgmentInput, SameStoryJudge, Verdict, _parse_verdict


class TestParseVerdict:
    def test_clean_same(self) -> None:
        assert _parse_verdict('{"verdict": "same", "reason": "x"}') == Verdict.SAME

    def test_clean_different(self) -> None:
        assert (
            _parse_verdict('{"verdict": "different", "reason": "x"}')
            == Verdict.DIFFERENT
        )

    def test_prose_around_json(self) -> None:
        text = 'Sure! Here is my verdict: {"verdict":"same","reason":"both about Q3"}'
        assert _parse_verdict(text) == Verdict.SAME

    def test_bad_json_undecided(self) -> None:
        assert _parse_verdict("{not json}") == Verdict.UNDECIDED

    def test_unknown_verdict_undecided(self) -> None:
        assert _parse_verdict('{"verdict": "maybe"}') == Verdict.UNDECIDED

    def test_empty_undecided(self) -> None:
        assert _parse_verdict("") == Verdict.UNDECIDED


class TestSameStoryJudge:
    def test_disabled_when_no_api_key(self) -> None:
        judge = SameStoryJudge(api_key="")
        assert judge.enabled is False
        assert (
            judge.judge(
                JudgmentInput(
                    title_a="a", body_a="", source_a="A",
                    title_b="b", body_b="", source_b="B",
                )
            )
            == Verdict.UNDECIDED
        )

    def test_enabled_with_api_key(self) -> None:
        judge = SameStoryJudge(api_key="sk-fake")
        assert judge.enabled is True

    def test_judge_returns_same_on_success(self) -> None:
        judge = SameStoryJudge(api_key="sk-fake")
        mock_response = MagicMock()
        mock_content = MagicMock()
        mock_content.text = '{"verdict": "same", "reason": "both about Q3"}'
        mock_response.content = [mock_content]
        judge._client = MagicMock()
        judge._client.messages.create.return_value = mock_response

        result = judge.judge(
            JudgmentInput(
                title_a="A", body_a="", source_a="A",
                title_b="B", body_b="", source_b="B",
            )
        )
        assert result == Verdict.SAME
        judge._client.messages.create.assert_called_once()

    def test_judge_swallows_api_errors_to_undecided(self) -> None:
        import anthropic

        judge = SameStoryJudge(api_key="sk-fake")
        judge._client = MagicMock()
        judge._client.messages.create.side_effect = anthropic.APIError(
            message="boom",
            request=MagicMock(),
            body=None,
        )
        result = judge.judge(
            JudgmentInput(
                title_a="A", body_a="", source_a="A",
                title_b="B", body_b="", source_b="B",
            )
        )
        assert result == Verdict.UNDECIDED
