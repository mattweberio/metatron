"""Tests for the feedback analysis pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from metatron.domain.analytics import (
    DRIFT_THRESHOLD,
    MIN_SIGNALS_FOR_RATE,
    CategoryStats,
    FeedbackAnalysisResult,
    SourceStats,
    compute_analysis,
)
from metatron.pipelines.feedback_analysis import (
    recall_feedback_raw,
    recall_latest_analysis,
    run_feedback_analysis,
    store_analysis,
)


# ---------------------------------------------------------------------------
# SourceStats
# ---------------------------------------------------------------------------

class TestSourceStats:
    def test_total(self):
        s = SourceStats(source="foo", likes=3, dislikes=2)
        assert s.total == 5

    def test_like_rate(self):
        s = SourceStats(source="foo", likes=3, dislikes=1)
        assert s.like_rate == pytest.approx(0.75)

    def test_like_rate_zero_total(self):
        s = SourceStats(source="foo")
        assert s.like_rate == 0.0


# ---------------------------------------------------------------------------
# CategoryStats
# ---------------------------------------------------------------------------

class TestCategoryStats:
    def test_total(self):
        c = CategoryStats(category="tech", likes=5, dislikes=5)
        assert c.total == 10

    def test_like_rate(self):
        c = CategoryStats(category="tech", likes=2, dislikes=8)
        assert c.like_rate == pytest.approx(0.2)

    def test_like_rate_zero_total(self):
        c = CategoryStats(category="tech")
        assert c.like_rate == 0.0


# ---------------------------------------------------------------------------
# FeedbackAnalysisResult.summary_text
# ---------------------------------------------------------------------------

class TestSummaryText:
    def _base(self, **kwargs) -> FeedbackAnalysisResult:
        return FeedbackAnalysisResult(**kwargs)

    def test_includes_date_and_counts(self):
        r = FeedbackAnalysisResult(
            total_feedback=10,
            recent_feedback=4,
            historical_feedback=6,
        )
        text = r.summary_text(date="2026-03-15")
        assert "2026-03-15" in text
        assert "10 signals" in text
        assert "4 last 7d" in text
        assert "6 prior 23d" in text

    def test_no_sources_skips_ranking(self):
        r = FeedbackAnalysisResult(total_feedback=2)
        text = r.summary_text(date="2026-01-01")
        assert "Highest engagement" not in text

    def test_source_ranking_shown_when_qualified(self):
        r = FeedbackAnalysisResult(
            total_feedback=20,
            source_stats={
                "TechCrunch": SourceStats("TechCrunch", likes=8, dislikes=2),
                "Hacker News": SourceStats("Hacker News", likes=3, dislikes=7),
                "BBC": SourceStats("BBC", likes=5, dislikes=5),
                "Aeon": SourceStats("Aeon", likes=6, dislikes=4),
            },
        )
        text = r.summary_text(date="2026-01-01")
        assert "Highest engagement" in text
        assert "TechCrunch" in text

    def test_source_with_too_few_signals_excluded(self):
        r = FeedbackAnalysisResult(
            total_feedback=5,
            source_stats={
                "Tiny": SourceStats("Tiny", likes=1, dislikes=0),  # total=1 < MIN_SIGNALS_FOR_RATE
            },
        )
        text = r.summary_text(date="2026-01-01")
        assert "Highest engagement" not in text

    def test_drift_signals_shown(self):
        r = FeedbackAnalysisResult(
            total_feedback=30,
            drift_signals=[
                {
                    "source": "TechCrunch",
                    "recent_rate": 0.9,
                    "historical_rate": 0.4,
                    "delta": 0.5,
                    "recent_total": 10,
                    "historical_total": 10,
                }
            ],
        )
        text = r.summary_text(date="2026-01-01")
        assert "Preference drift detected" in text
        assert "TechCrunch" in text
        assert "up" in text

    def test_no_drift_message(self):
        r = FeedbackAnalysisResult(total_feedback=5)
        text = r.summary_text(date="2026-01-01")
        assert "No significant preference drift detected" in text

    def test_zero_engagement_sources(self):
        r = FeedbackAnalysisResult(
            total_feedback=5,
            zero_engagement_sources=["AP News", "BBC"],
        )
        text = r.summary_text(date="2026-01-01")
        assert "Zero engagement" in text
        assert "AP News" in text
        assert "BBC" in text

    def test_category_breakdown(self):
        r = FeedbackAnalysisResult(
            total_feedback=10,
            category_stats={
                "tech": CategoryStats("tech", likes=5, dislikes=2),
                "ai": CategoryStats("ai", likes=3, dislikes=0),
            },
        )
        text = r.summary_text(date="2026-01-01")
        assert "By category" in text
        assert "tech" in text


# ---------------------------------------------------------------------------
# compute_analysis
# ---------------------------------------------------------------------------

def _make_memory(
    signal: str,
    source: str = "TechCrunch",
    category: str = "tech",
    days_ago: int = 1,
) -> dict:
    """Build a minimal feedback memory dict using article_source (real format)."""
    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    return {
        "content": f"{signal} feedback on {source}",
        "metadata": {"signal": signal, "article_source": source, "category": category},
        "created_at": ts,
    }


def _make_real_memory(
    rating: str,
    article_source: str = "Hacker News",
    category: str = "tech",
    title: str = "Test Article",
    days_ago: int = 1,
) -> dict:
    """Build a memory matching real AutoMem format (rating, article_source, source=homura-sentinel)."""
    action = "liked" if rating == "good" else "disliked"
    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    return {
        "content": f'User {action} article: "{title}" ({category}). Source: {article_source}. More like this.',
        "tags": [
            "sentinel:item:feedback",
            f"sentinel:feedback:{'prefer' if rating == 'good' else 'avoid'}:{category}",
        ],
        "metadata": {
            "rating": rating,
            "article_source": article_source,
            "category": category,
            "source": "homura-sentinel",  # system sender — should be ignored
            "kind": "article",
        },
        "created_at": ts,
    }


class TestComputeAnalysis:
    def test_counts_total_feedback(self):
        memories = [_make_memory("positive"), _make_memory("negative")]
        result = compute_analysis(memories, [])
        assert result.total_feedback == 2

    def test_splits_recent_historical(self):
        now = datetime.now(timezone.utc)
        memories = [
            _make_memory("positive", days_ago=2),   # recent (< 7d)
            _make_memory("positive", days_ago=14),  # historical (7-30d)
        ]
        result = compute_analysis(memories, [], now=now)
        assert result.recent_feedback == 1
        assert result.historical_feedback == 1

    def test_excludes_older_than_30d(self):
        memories = [_make_memory("positive", days_ago=35)]
        result = compute_analysis(memories, [])
        assert result.total_feedback == 0

    def test_ignores_unknown_signal(self):
        memories = [{"content": "x", "metadata": {"signal": "meh", "source": "A"}}]
        result = compute_analysis(memories, [])
        assert result.total_feedback == 0

    def test_per_source_stats(self):
        memories = [
            _make_memory("positive", source="TechCrunch"),
            _make_memory("positive", source="TechCrunch"),
            _make_memory("negative", source="TechCrunch"),
        ]
        result = compute_analysis(memories, [])
        stats = result.source_stats["TechCrunch"]
        assert stats.likes == 2
        assert stats.dislikes == 1

    def test_per_category_stats(self):
        memories = [
            _make_memory("positive", category="ai"),
            _make_memory("negative", category="ai"),
            _make_memory("positive", category="tech"),
        ]
        result = compute_analysis(memories, [])
        assert result.category_stats["ai"].likes == 1
        assert result.category_stats["ai"].dislikes == 1
        assert result.category_stats["tech"].likes == 1

    def test_drift_detection(self):
        now = datetime.now(timezone.utc)
        # Recent: 9 positive / 1 negative = 90% like rate
        recent = [_make_memory("positive", source="A", days_ago=2)] * 9
        recent += [_make_memory("negative", source="A", days_ago=2)]
        # Historical: 2 positive / 8 negative = 20% like rate
        historical = [_make_memory("positive", source="A", days_ago=15)] * 2
        historical += [_make_memory("negative", source="A", days_ago=15)] * 8
        result = compute_analysis(recent + historical, [], now=now)
        assert len(result.drift_signals) == 1
        d = result.drift_signals[0]
        assert d["source"] == "A"
        assert d["delta"] == pytest.approx(0.7, abs=0.01)

    def test_drift_requires_min_signals_in_both_windows(self):
        now = datetime.now(timezone.utc)
        # Only 1 recent signal — below MIN_SIGNALS_FOR_RATE
        memories = [_make_memory("positive", source="A", days_ago=2)]
        memories += [_make_memory("negative", source="A", days_ago=15)] * 5
        result = compute_analysis(memories, [], now=now)
        assert len(result.drift_signals) == 0

    def test_drift_below_threshold_not_flagged(self):
        now = datetime.now(timezone.utc)
        # Both windows: ~50% — no meaningful drift
        memories = (
            [_make_memory("positive", source="A", days_ago=2)] * 3
            + [_make_memory("negative", source="A", days_ago=2)] * 3
            + [_make_memory("positive", source="A", days_ago=15)] * 3
            + [_make_memory("negative", source="A", days_ago=15)] * 3
        )
        result = compute_analysis(memories, [], now=now)
        assert len(result.drift_signals) == 0

    def test_zero_engagement_sources(self):
        memories = [_make_memory("positive", source="TechCrunch")]
        result = compute_analysis(memories, known_sources=["TechCrunch", "BBC", "Aeon"])
        assert "BBC" in result.zero_engagement_sources
        assert "Aeon" in result.zero_engagement_sources
        assert "TechCrunch" not in result.zero_engagement_sources

    def test_no_timestamp_counts_as_in_window(self):
        memories = [{"content": "x", "metadata": {"signal": "positive", "source": "A"}}]
        result = compute_analysis(memories, [])
        assert result.total_feedback == 1

    def test_skips_non_dict_metadata(self):
        memories = [{"content": "x", "metadata": "bad"}]
        result = compute_analysis(memories, [])
        assert result.total_feedback == 0

    def test_real_memory_format_liked(self):
        """Real AutoMem memories have no metadata.signal — parse from content."""
        ts = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        memory = {
            "content": 'User liked article: "The Appalling Stupidity of Spotify\'s AI DJ" (tech). Source: Hacker News. More like this.',
            "tags": ["sentinel:item:feedback", "sentinel:item:feedback:article", "sentinel:feedback:prefer:tech"],
            "created_at": ts,
        }
        result = compute_analysis([memory], [])
        assert result.total_feedback == 1
        assert result.source_stats["Hacker News"].likes == 1
        assert result.category_stats["tech"].likes == 1

    def test_real_memory_format_disliked(self):
        ts = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        memory = {
            "content": 'User disliked project idea: "Production Distance Metric" (homurai). Source: Vibe Coding Blog. Less of this.',
            "tags": ["sentinel:item:feedback", "sentinel:feedback:avoid:homurai"],
            "created_at": ts,
        }
        result = compute_analysis([memory], [])
        assert result.total_feedback == 1
        assert result.source_stats["Vibe Coding Blog"].dislikes == 1
        assert result.category_stats["homurai"].dislikes == 1

    def test_real_and_structured_memories_combined(self):
        """Both formats coexist — article_source metadata takes precedence when present."""
        ts = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        structured = {"content": "x", "metadata": {"signal": "positive", "article_source": "Structured", "category": "tech"}, "created_at": ts}
        real = {
            "content": 'User liked article: "Y" (ai). Source: Real Source. More like this.',
            "tags": ["sentinel:feedback:prefer:ai"],
            "created_at": ts,
        }
        result = compute_analysis([structured, real], [])
        assert result.total_feedback == 2
        assert "Structured" in result.source_stats
        assert "Real Source" in result.source_stats

    def test_real_format_rating_good(self):
        """Real AutoMem format: rating='good' maps to positive signal."""
        memory = _make_real_memory("good", article_source="Hacker News", category="tech")
        result = compute_analysis([memory], [])
        assert result.total_feedback == 1
        assert result.source_stats["Hacker News"].likes == 1
        assert result.category_stats["tech"].likes == 1

    def test_real_format_rating_bad(self):
        """Real AutoMem format: rating='bad' maps to negative signal."""
        memory = _make_real_memory("bad", article_source="TechCrunch AI", category="ai")
        result = compute_analysis([memory], [])
        assert result.total_feedback == 1
        assert result.source_stats["TechCrunch AI"].dislikes == 1

    def test_real_format_ignores_homura_sentinel_source(self):
        """metadata.source = 'homura-sentinel' is never used as the article source."""
        memory = _make_real_memory("good", article_source="Stratechery", category="writing")
        result = compute_analysis([memory], [])
        assert "homura-sentinel" not in result.source_stats
        assert "Stratechery" in result.source_stats

    def test_drift_sorted_by_magnitude_descending(self):
        now = datetime.now(timezone.utc)

        def source_memories(name: str, recent_likes: int, hist_likes: int) -> list[dict]:
            out = []
            for _ in range(recent_likes):
                out.append(_make_memory("positive", source=name, days_ago=2))
            for _ in range(MIN_SIGNALS_FOR_RATE - recent_likes):
                out.append(_make_memory("negative", source=name, days_ago=2))
            for _ in range(hist_likes):
                out.append(_make_memory("positive", source=name, days_ago=15))
            for _ in range(MIN_SIGNALS_FOR_RATE - hist_likes):
                out.append(_make_memory("negative", source=name, days_ago=15))
            return out

        memories = source_memories("A", 3, 0) + source_memories("B", 3, 1)
        result = compute_analysis(memories, [], now=now)
        assert len(result.drift_signals) >= 2
        deltas = [abs(d["delta"]) for d in result.drift_signals]
        assert deltas == sorted(deltas, reverse=True)


# ---------------------------------------------------------------------------
# recall_feedback_raw
# ---------------------------------------------------------------------------

class TestRecallFeedbackRaw:
    def test_delegates_to_recall_feedback_memories(self):
        automem = MagicMock()
        expected = [{"content": "x", "metadata": {}}]
        with patch(
            "metatron.pipelines.feedback_analysis.recall_feedback_memories",
            return_value=expected,
        ) as mock_recall:
            result = recall_feedback_raw(automem, limit=50)
        mock_recall.assert_called_once_with(automem, limit=50)
        assert result == expected

    def test_returns_empty_list_on_no_results(self):
        automem = MagicMock()
        with patch(
            "metatron.pipelines.feedback_analysis.recall_feedback_memories",
            return_value=[],
        ):
            assert recall_feedback_raw(automem) == []


# ---------------------------------------------------------------------------
# recall_latest_analysis
# ---------------------------------------------------------------------------

class TestRecallLatestAnalysis:
    def test_returns_first_content_string(self):
        automem = MagicMock()
        with patch(
            "metatron.pipelines.feedback_analysis.extract_memory_contents",
            return_value=["latest summary"],
        ):
            result = recall_latest_analysis(automem)
        assert result == "latest summary"

    def test_returns_none_when_no_memories(self):
        automem = MagicMock()
        with patch(
            "metatron.pipelines.feedback_analysis.extract_memory_contents",
            return_value=[],
        ):
            assert recall_latest_analysis(automem) is None


# ---------------------------------------------------------------------------
# store_analysis
# ---------------------------------------------------------------------------

class TestStoreAnalysis:
    def test_stores_summary_in_automem(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "abc123"}
        result = FeedbackAnalysisResult(total_feedback=5)
        stored = store_analysis(result, automem, "2026-03-15")
        assert stored is True
        assert result.stored is True
        assert result.memory_id == "abc123"
        automem.store_memory.assert_called_once()
        call_kwargs = automem.store_memory.call_args[1]
        assert "metatron:feedback-analysis" in call_kwargs["tags"]
        assert "metatron:date:2026-03-15" in call_kwargs["tags"]

    def test_truncates_long_content(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "x"}
        # Build a result with many drift signals to generate a long summary
        result = FeedbackAnalysisResult(
            total_feedback=100,
            drift_signals=[
                {
                    "source": f"Source{i}",
                    "recent_rate": 0.9,
                    "historical_rate": 0.1,
                    "delta": 0.8,
                    "recent_total": 10,
                    "historical_total": 10,
                }
                for i in range(50)
            ],
        )
        store_analysis(result, automem, "2026-03-15")
        content = automem.store_memory.call_args[1]["content"]
        assert len(content) <= 2000

    def test_returns_false_when_store_fails(self):
        automem = MagicMock()
        automem.store_memory.return_value = None
        result = FeedbackAnalysisResult(total_feedback=1)
        stored = store_analysis(result, automem, "2026-03-15")
        assert stored is False
        assert result.stored is False

    def test_includes_metadata(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "y"}
        result = FeedbackAnalysisResult(
            total_feedback=10,
            recent_feedback=3,
            historical_feedback=7,
            drift_signals=[{"source": "A", "delta": 0.5, "recent_rate": 0.8, "historical_rate": 0.3, "recent_total": 5, "historical_total": 5}],
            zero_engagement_sources=["BBC"],
        )
        store_analysis(result, automem, "2026-03-15")
        meta = automem.store_memory.call_args[1]["metadata"]
        assert meta["total_feedback"] == 10
        assert meta["recent_feedback"] == 3
        assert meta["historical_feedback"] == 7
        assert meta["drift_count"] == 1
        assert meta["zero_engagement_count"] == 1


# ---------------------------------------------------------------------------
# run_feedback_analysis (integration-style)
# ---------------------------------------------------------------------------

class TestRunFeedbackAnalysis:
    def _mock_config(self):
        cfg = MagicMock()
        cfg.automem_url = "http://localhost:8001"
        cfg.automem_api_key = "test"
        return cfg

    def test_recall_failure_sets_error(self):
        with (
            patch("metatron.pipelines.feedback_analysis.create_automem_client"),
            patch(
                "metatron.pipelines.feedback_analysis.recall_feedback_memories",
                side_effect=RuntimeError("connection refused"),
            ),
        ):
            result = run_feedback_analysis(self._mock_config())
        assert result.error is not None
        assert "Recall failed" in result.error

    def test_stores_result_on_success(self):
        memories = [_make_memory("positive"), _make_memory("negative")]
        with (
            patch("metatron.pipelines.feedback_analysis.create_automem_client") as mock_create,
            patch("metatron.pipelines.feedback_analysis.recall_feedback_memories", return_value=memories),
        ):
            client = MagicMock()
            client.store_memory.return_value = {"memory_id": "z"}
            mock_create.return_value = client
            result = run_feedback_analysis(self._mock_config())
        assert result.total_feedback == 2
        client.store_memory.assert_called_once()

    def test_storage_failure_does_not_crash(self):
        memories = [_make_memory("positive")]
        with (
            patch("metatron.pipelines.feedback_analysis.create_automem_client") as mock_create,
            patch("metatron.pipelines.feedback_analysis.recall_feedback_memories", return_value=memories),
        ):
            client = MagicMock()
            client.store_memory.side_effect = RuntimeError("timeout")
            mock_create.return_value = client
            result = run_feedback_analysis(self._mock_config())
        # Should complete without raising
        assert result.total_feedback == 1

    def test_uses_known_sources_from_arg(self):
        with (
            patch("metatron.pipelines.feedback_analysis.create_automem_client"),
            patch("metatron.pipelines.feedback_analysis.recall_feedback_memories", return_value=[]),
            patch("metatron.pipelines.feedback_analysis.store_analysis"),
        ):
            result = run_feedback_analysis(
                self._mock_config(), known_sources=["BBC", "TechCrunch"]
            )
        assert "BBC" in result.zero_engagement_sources
        assert "TechCrunch" in result.zero_engagement_sources
