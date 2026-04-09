"""Tests for preference-weighted article scorer."""

from __future__ import annotations

import pytest

from metatron.domain.scorer import (
    PreferenceVector,
    build_preference_vector,
    rank_by_preference,
    score_item,
)
from metatron.models import FeedItem


def _make_item(
    category: str = "tech",
    source: str = "HN",
    url: str = "https://example.com",
) -> FeedItem:
    return FeedItem(
        title="Test Article",
        url=url,
        summary="",
        source=source,
        category=category,
        published=None,
    )


def _make_memory(signal: str, category: str = "", source: str = "") -> dict:
    return {
        "content": f"Feedback: {signal}",
        "metadata": {"signal": signal, "category": category, "source": source},
    }


class TestBuildPreferenceVector:
    def test_empty_memories_returns_empty_vector(self) -> None:
        vector = build_preference_vector([])
        assert vector.categories == {}
        assert vector.sources == {}

    def test_positive_signal_increases_category(self) -> None:
        memories = [_make_memory("positive", category="tech")]
        vector = build_preference_vector(memories)
        assert vector.categories["tech"] > 0

    def test_negative_signal_decreases_category(self) -> None:
        memories = [_make_memory("negative", category="politics")]
        vector = build_preference_vector(memories)
        assert vector.categories["politics"] < 0

    def test_source_signal_recorded(self) -> None:
        memories = [_make_memory("positive", source="HackerNews")]
        vector = build_preference_vector(memories)
        assert vector.sources["HackerNews"] > 0

    def test_multiple_positives_accumulate(self) -> None:
        memories = [
            _make_memory("positive", category="tech"),
            _make_memory("positive", category="tech"),
        ]
        vector = build_preference_vector(memories)
        assert vector.categories["tech"] > 0.25

    def test_scores_clamped_to_positive_max(self) -> None:
        memories = [_make_memory("positive", category="tech")] * 10
        vector = build_preference_vector(memories)
        assert vector.categories["tech"] == 1.0

    def test_scores_clamped_to_negative_min(self) -> None:
        memories = [_make_memory("negative", category="spam")] * 10
        vector = build_preference_vector(memories)
        assert vector.categories["spam"] == -1.0

    def test_opposite_signals_cancel(self) -> None:
        memories = [
            _make_memory("positive", category="tech"),
            _make_memory("negative", category="tech"),
        ]
        vector = build_preference_vector(memories)
        assert vector.categories["tech"] == pytest.approx(0.0)

    def test_unknown_signal_ignored(self) -> None:
        memories = [_make_memory("neutral", category="tech")]
        vector = build_preference_vector(memories)
        assert "tech" not in vector.categories

    def test_missing_metadata_ignored(self) -> None:
        memories = [{"content": "no metadata"}]
        vector = build_preference_vector(memories)
        assert vector.categories == {}
        assert vector.sources == {}

    def test_non_dict_metadata_ignored(self) -> None:
        memories = [{"content": "x", "metadata": "not-a-dict"}]
        vector = build_preference_vector(memories)
        assert vector.categories == {}

    def test_category_and_source_in_same_memory(self) -> None:
        memories = [_make_memory("positive", category="ai", source="ArXiv")]
        vector = build_preference_vector(memories)
        assert vector.categories["ai"] > 0
        assert vector.sources["ArXiv"] > 0

    def test_empty_category_not_recorded(self) -> None:
        memories = [_make_memory("positive", category="", source="HN")]
        vector = build_preference_vector(memories)
        assert "" not in vector.categories
        assert "HN" in vector.sources

    def test_tag_based_positive_signal(self) -> None:
        """Tag sentinel:feedback:prefer:CATEGORY drives positive signal when no metadata."""
        memories = [{
            "content": "User liked article: 'Test' (tech). Source: HN. More like this.",
            "tags": ["sentinel:item:feedback", "sentinel:feedback:prefer:tech"],
        }]
        vector = build_preference_vector(memories)
        assert vector.categories.get("tech", 0) > 0

    def test_tag_based_negative_signal(self) -> None:
        """Tag sentinel:feedback:avoid:CATEGORY drives negative signal when no metadata."""
        memories = [{
            "content": "User disliked article: 'Test' (security). Source: HN. Less of this.",
            "tags": ["sentinel:item:feedback", "sentinel:feedback:avoid:security"],
        }]
        vector = build_preference_vector(memories)
        assert vector.categories.get("security", 0) < 0

    def test_tag_based_metatron_prefix(self) -> None:
        """metatron:feedback:prefer: tag also works."""
        memories = [{
            "content": "Feedback",
            "tags": ["metatron:feedback:prefer:ai-engineering"],
        }]
        vector = build_preference_vector(memories)
        assert vector.categories.get("ai-engineering", 0) > 0

    def test_legacy_rating_good_bad(self) -> None:
        """Legacy Slack bot stores rating='good'/'bad', not signal='positive'/'negative'."""
        memories = [
            {"content": "x", "metadata": {"rating": "good", "category": "tech"}},
            {"content": "y", "metadata": {"rating": "bad", "category": "spam"}},
        ]
        vector = build_preference_vector(memories)
        assert vector.categories["tech"] > 0
        assert vector.categories["spam"] < 0

    def test_legacy_article_source_key(self) -> None:
        """Legacy Slack bot stores article_source, not source."""
        memories = [{
            "content": "x",
            "metadata": {"rating": "good", "article_source": "The Verge"},
        }]
        vector = build_preference_vector(memories)
        assert vector.sources.get("The Verge", 0) > 0


class TestScoreItem:
    def test_no_signal_returns_zero(self) -> None:
        item = _make_item(category="tech", source="HN")
        vector = PreferenceVector()
        assert score_item(item, vector) == 0.0

    def test_positive_category_positive_score(self) -> None:
        item = _make_item(category="tech")
        vector = PreferenceVector(categories={"tech": 0.5})
        assert score_item(item, vector) > 0

    def test_negative_category_negative_score(self) -> None:
        item = _make_item(category="politics")
        vector = PreferenceVector(categories={"politics": -0.5})
        assert score_item(item, vector) < 0

    def test_averages_category_and_source(self) -> None:
        item = _make_item(category="tech", source="HN")
        vector = PreferenceVector(categories={"tech": 1.0}, sources={"HN": 0.5})
        score = score_item(item, vector)
        assert score == pytest.approx(0.75)

    def test_only_source_used_when_category_unknown(self) -> None:
        item = _make_item(category="unknown", source="HN")
        vector = PreferenceVector(sources={"HN": 0.8})
        # Average of cat(0.0) + source(0.8) = 0.4
        assert score_item(item, vector) == pytest.approx(0.4)

    def test_only_category_used_when_source_unknown(self) -> None:
        item = _make_item(category="tech", source="unknown-source")
        vector = PreferenceVector(categories={"tech": 0.6})
        # Average of cat(0.6) + source(0.0) = 0.3
        assert score_item(item, vector) == pytest.approx(0.3)

    def test_mixed_signals_averaged(self) -> None:
        item = _make_item(category="tech", source="HN")
        vector = PreferenceVector(categories={"tech": 1.0}, sources={"HN": -1.0})
        assert score_item(item, vector) == pytest.approx(0.0)


class TestRankByPreference:
    def test_empty_list_returns_empty(self) -> None:
        vector = PreferenceVector(categories={"tech": 1.0})
        assert rank_by_preference([], vector) == []

    def test_preferred_items_surface_first(self) -> None:
        items = [
            _make_item(category="politics", url="https://a.com"),
            _make_item(category="tech", url="https://b.com"),
        ]
        vector = PreferenceVector(categories={"tech": 0.5, "politics": -0.5})
        ranked = rank_by_preference(items, vector)
        assert ranked[0].url == "https://b.com"
        assert ranked[1].url == "https://a.com"

    def test_neutral_items_not_penalized(self) -> None:
        items = [
            _make_item(category="unknown", url="https://a.com"),
            _make_item(category="tech", url="https://b.com"),
        ]
        vector = PreferenceVector(categories={"tech": 0.5})
        ranked = rank_by_preference(items, vector)
        assert ranked[0].url == "https://b.com"

    def test_disliked_items_sink_to_bottom(self) -> None:
        items = [
            _make_item(category="spam", url="https://a.com"),
            _make_item(category="science", url="https://b.com"),
            _make_item(category="tech", url="https://c.com"),
        ]
        vector = PreferenceVector(categories={"spam": -1.0, "tech": 0.5})
        ranked = rank_by_preference(items, vector)
        assert ranked[-1].url == "https://a.com"

    def test_preserves_all_items(self) -> None:
        items = [_make_item(url=f"https://example.com/{i}") for i in range(5)]
        vector = PreferenceVector()
        ranked = rank_by_preference(items, vector)
        assert len(ranked) == 5

    def test_no_signal_vector_preserves_order(self) -> None:
        items = [
            _make_item(url="https://a.com"),
            _make_item(url="https://b.com"),
            _make_item(url="https://c.com"),
        ]
        vector = PreferenceVector()
        ranked = rank_by_preference(items, vector)
        # All score 0.0 — stable sort preserves original order
        assert [i.url for i in ranked] == [i.url for i in items]
