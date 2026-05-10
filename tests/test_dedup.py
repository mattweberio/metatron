"""Tests for the layered dedup pipeline."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from metatron.dedup import DedupConfig, decide
from metatron.llm import JudgmentInput, SameStoryJudge, Verdict


class _FakeJudge:
    """Replaces SameStoryJudge with a programmable verdict."""

    def __init__(self, verdict: Verdict = Verdict.UNDECIDED) -> None:
        self._verdict = verdict
        self.calls: list[JudgmentInput] = []

    @property
    def enabled(self) -> bool:
        return True

    def judge(self, c: JudgmentInput) -> Verdict:
        self.calls.append(c)
        return self._verdict


def _row(
    *,
    id: str = "row",
    title: str = "",
    summary: str = "",
    body: str = "",
    canonical_url: str = "",
    cluster_id: str | None = None,
) -> dict:
    return {
        "id": id,
        "title": title,
        "summary": summary,
        "body": body,
        "canonical_url": canonical_url,
        "cluster_id": cluster_id,
        "source": "test",
    }


class TestLayer1CanonicalUrl:
    def test_exact_canonical_url_is_duplicate(self, disabled_judge: SameStoryJudge) -> None:
        history = [_row(id="h1", canonical_url="https://example.com/a")]
        candidate = _row(canonical_url="https://example.com/a", title="t")
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "duplicate"
        assert decision.canonical_article_id == "h1"


class TestLayer2NormalizedTitle:
    def test_same_normalized_title_joins_cluster(self, disabled_judge: SameStoryJudge) -> None:
        history = [_row(id="h1", title="BREAKING: Apple buys company")]
        candidate = _row(
            canonical_url="https://other.com/b",
            title="Apple buys company",
        )
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "cluster"
        assert decision.canonical_article_id == "h1"

    def test_different_titles_no_match(self, disabled_judge: SameStoryJudge) -> None:
        history = [_row(id="h1", title="Apple buys company")]
        candidate = _row(canonical_url="https://x/1", title="Google releases Android")
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "new"


class TestLayer3TokenOverlap:
    def test_below_threshold_is_new(self, disabled_judge: SameStoryJudge) -> None:
        history = [
            _row(id="h1", title="Apple announces vision pro launch date"),
        ]
        candidate = _row(
            canonical_url="https://x/2",
            title="Google releases new Android phone hardware",
        )
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "new"

    def test_high_overlap_without_llm_clusters(self, disabled_judge: SameStoryJudge) -> None:
        # With LLM disabled and overlap >= token_threshold (0.45), join.
        history = [
            _row(
                id="h1",
                title="Apple announces Vision Pro release date for February",
                summary="The Vision Pro headset launches in February",
            )
        ]
        candidate = _row(
            canonical_url="https://b/2",
            title="Apple Vision Pro release date announced for February",
            summary="Cupertino confirms Vision Pro headset February release",
        )
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "cluster"
        assert decision.canonical_article_id == "h1"


class TestLayer4LLM:
    def test_llm_same_verdict_clusters(self) -> None:
        judge = _FakeJudge(Verdict.SAME)
        history = [
            _row(
                id="h1",
                title="OpenAI GPT-5 release window leaks ahead of summer launch",
                summary="OpenAI internal docs hint at summer release for GPT-5",
            )
        ]
        candidate = _row(
            canonical_url="https://b/2",
            title="Reports: OpenAI's GPT-5 will release this summer",
            summary="A leaked OpenAI memo points to summer release for GPT-5",
        )
        decision = decide(candidate, history, judge)  # type: ignore[arg-type]
        assert decision.status == "cluster"
        assert decision.canonical_article_id == "h1"
        assert len(judge.calls) == 1

    def test_llm_different_verdict_is_new(self) -> None:
        judge = _FakeJudge(Verdict.DIFFERENT)
        history = [
            _row(
                id="h1",
                title="OpenAI raises new round at $300B valuation",
                summary="OpenAI funding round closes at record valuation",
            )
        ]
        candidate = _row(
            canonical_url="https://b/2",
            title="OpenAI launches enterprise tier with new pricing",
            summary="OpenAI announces enterprise pricing for new tier",
        )
        decision = decide(candidate, history, judge)  # type: ignore[arg-type]
        assert decision.status == "new"
        assert len(judge.calls) >= 1

    def test_llm_caps_calls_at_5(self) -> None:
        judge = _FakeJudge(Verdict.DIFFERENT)
        history = [
            _row(
                id=f"h{i}",
                title=f"Apple Vision Pro article {i}",
                summary="Vision Pro coverage",
            )
            for i in range(20)
        ]
        candidate = _row(
            canonical_url="https://b/2",
            title="Apple Vision Pro launch coverage",
            summary="Vision Pro launch reporting",
        )
        decide(candidate, history, judge)  # type: ignore[arg-type]
        assert len(judge.calls) <= 5

    def test_undecided_treated_as_different(self) -> None:
        judge = _FakeJudge(Verdict.UNDECIDED)
        history = [
            _row(
                id="h1",
                title="Apple Vision Pro launches",
                summary="The headset is now on sale",
            )
        ]
        candidate = _row(
            canonical_url="https://b/2",
            title="Apple Vision Pro now available",
            summary="The headset is available for purchase",
        )
        decision = decide(candidate, history, judge)  # type: ignore[arg-type]
        assert decision.status == "new"


class TestClusterPropagation:
    def test_joining_clustered_article_returns_cluster_id(self, disabled_judge: SameStoryJudge) -> None:
        history = [
            _row(
                id="h1",
                canonical_url="https://x/1",
                title="Hello world",
                cluster_id="cluster-123",
            )
        ]
        candidate = _row(canonical_url="https://x/1", title="Hello world")
        decision = decide(candidate, history, disabled_judge)
        assert decision.status == "duplicate"
        assert decision.cluster_id == "cluster-123"


class TestConfig:
    def test_thresholds_respected(self, disabled_judge: SameStoryJudge) -> None:
        history = [_row(id="h1", title="Apple Q3 earnings beat", summary="Revenue up 5%")]
        candidate = _row(
            canonical_url="https://b/2",
            title="Apple Q3 earnings beat",
            summary="Revenue up 5%",
        )
        # With aggressive token_threshold, should still cluster.
        decision = decide(
            candidate,
            history,
            disabled_judge,
            config=DedupConfig(token_threshold=0.1, llm_threshold=0.1),
        )
        # Layer 2 (normalized title) catches this first.
        assert decision.status == "cluster"
