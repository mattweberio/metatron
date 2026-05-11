"""Tests for the batched dedup pipeline."""

from __future__ import annotations

from metatron.dedup import (
    CheapDecision,
    DedupConfig,
    build_batch_plan,
    cheap_decide,
    run_batch,
)
from metatron.llm import BatchJudge, ClusterGroup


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


class TestCheapLayers:
    def test_canonical_url_match_is_duplicate(self) -> None:
        history = [_row(id="h1", canonical_url="https://example.com/a")]
        candidate = _row(canonical_url="https://example.com/a", title="t")
        decision = cheap_decide(candidate, history)
        assert decision.status == "duplicate"
        assert decision.canonical_article_id == "h1"

    def test_normalized_title_match_is_cluster(self) -> None:
        history = [_row(id="h1", title="BREAKING: Apple buys company")]
        candidate = _row(
            canonical_url="https://other.com/b", title="Apple buys company"
        )
        decision = cheap_decide(candidate, history)
        assert decision.status == "cluster"
        assert decision.canonical_article_id == "h1"

    def test_no_match_is_candidate(self) -> None:
        history = [_row(id="h1", title="Apple buys company")]
        candidate = _row(
            canonical_url="https://x/1",
            title="Google releases Android",
        )
        decision = cheap_decide(candidate, history)
        assert decision.status == "candidate"


class TestBuildBatchPlan:
    def test_every_candidate_is_included(self) -> None:
        cands = [
            {"canonical_url": "u1", "source_url": "u1", "title": "a", "summary": "", "body": "", "source": "S"},
            {"canonical_url": "u2", "source_url": "u2", "title": "b", "summary": "", "body": "", "source": "S"},
        ]
        plan = build_batch_plan(cands, history=[])
        assert len(plan.items) == 2
        assert plan.candidate_ids == {c["_ref_id"] for c in cands}

    def test_history_peers_only_above_threshold(self) -> None:
        cands = [
            {
                "canonical_url": "u1",
                "source_url": "u1",
                "title": "Apple Vision Pro launch date confirmed",
                "summary": "Apple Vision Pro launch date Vision Pro release announcement",
                "body": "",
                "source": "S",
            }
        ]
        history = [
            _row(
                id="h1",
                title="Apple Vision Pro launch date confirmed",
                summary="Apple Vision Pro launch announcement confirmed release",
            ),
            _row(
                id="h2",
                title="Google releases Android update",
                summary="Android phone hardware release announcement",
            ),
        ]
        plan = build_batch_plan(cands, history, config=DedupConfig(llm_threshold=0.3))
        ref_ids = {item.ref_id for item in plan.items}
        assert "h1" in ref_ids
        assert "h2" not in ref_ids

    def test_history_peer_cap_respected(self) -> None:
        cands = [
            {
                "canonical_url": "u",
                "source_url": "u",
                "title": "Apple announcement",
                "summary": "Apple announcement Apple",
                "body": "",
                "source": "S",
            }
        ]
        history = [
            _row(id=f"h{i}", title="Apple announcement", summary="Apple announcement")
            for i in range(20)
        ]
        plan = build_batch_plan(
            cands, history, config=DedupConfig(llm_threshold=0.1, history_pair_cap=3)
        )
        non_candidate_items = [
            item for item in plan.items if item.ref_id not in plan.candidate_ids
        ]
        assert len(non_candidate_items) == 3


class _FakeJudge:
    def __init__(self, groups: list[list[str]]) -> None:
        self._groups = groups
        self.call_count = 0
        self._is_enabled = True

    @property
    def enabled(self) -> bool:
        return self._is_enabled

    def cluster(self, items) -> list[ClusterGroup]:
        self.call_count += 1
        return [ClusterGroup(ref_ids=list(g)) for g in self._groups]


class TestRunBatch:
    def test_single_llm_call_per_refresh(self) -> None:
        cands = [
            {"canonical_url": "u1", "source_url": "u1", "title": "a", "summary": "x", "body": "", "source": "S"},
            {"canonical_url": "u2", "source_url": "u2", "title": "b", "summary": "y", "body": "", "source": "S"},
        ]
        history = [_row(id="h1", title="h1", summary="h1")]
        plan = build_batch_plan(cands, history, config=DedupConfig(llm_threshold=0.0))
        judge = _FakeJudge(groups=[])
        run_batch(plan, judge)
        assert judge.call_count == 1

    def test_groups_with_candidate_are_returned(self) -> None:
        cands = [
            {
                "canonical_url": "u1",
                "source_url": "u1",
                "title": "Apple announces vision pro",
                "summary": "Apple vision pro announcement",
                "body": "",
                "source": "S",
            },
        ]
        plan_with_history = build_batch_plan(
            cands,
            history=[
                _row(
                    id="h1",
                    title="Apple announces vision pro",
                    summary="Apple vision pro announcement",
                )
            ],
            config=DedupConfig(llm_threshold=0.0),
        )
        cand_ref = next(iter(plan_with_history.candidate_ids))
        judge = _FakeJudge(groups=[[cand_ref, "h1"]])
        matches = run_batch(plan_with_history, judge)
        assert matches[cand_ref] == ["h1"]

    def test_no_groups_returns_empty_map(self) -> None:
        cands = [
            {"canonical_url": "u1", "source_url": "u1", "title": "a", "summary": "x", "body": "", "source": "S"},
        ]
        plan = build_batch_plan(cands, history=[])
        judge = _FakeJudge(groups=[])
        assert run_batch(plan, judge) == {}

    def test_disabled_judge_skips_call(self) -> None:
        cands = [
            {"canonical_url": "u1", "source_url": "u1", "title": "a", "summary": "x", "body": "", "source": "S"},
            {"canonical_url": "u2", "source_url": "u2", "title": "b", "summary": "y", "body": "", "source": "S"},
        ]
        plan = build_batch_plan(cands, history=[])

        class _Off(_FakeJudge):
            @property
            def enabled(self) -> bool:
                return False

        off = _Off(groups=[])
        assert run_batch(plan, off) == {}
        assert off.call_count == 0
