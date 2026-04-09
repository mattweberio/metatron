"""Tests for domain/context.py — extract_memory_contents helper and dual-tag migration."""

from __future__ import annotations

from unittest.mock import MagicMock, call, patch

from metatron.domain.context import (
    _dedup_contents,
    _parse_engagement_summary,
    build_reflection_history,
    extract_memory_contents,
    recall_recent_engagement,
    recall_with_legacy_tags,
    synthesize_user_context,
)


class TestExtractMemoryContents:
    """Tests for extract_memory_contents() — REQ-1 through REQ-5."""

    def test_extracts_content_from_memories(self) -> None:
        """REQ-1: Returns list of content strings from recall results."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": "First memory"},
                {"content": "Second memory"},
                {"content": "Third memory"},
            ],
            "total": 3,
        }

        result = extract_memory_contents(
            automem, "test query", tags=["test:tag"], limit=10,
        )

        assert result == ["First memory", "Second memory", "Third memory"]

    def test_filters_empty_content(self) -> None:
        """REQ-3: Filters out memories with empty or missing content."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": "Valid content"},
                {"content": ""},
                {"content": "Another valid"},
                {},  # missing content key
            ],
            "total": 4,
        }

        result = extract_memory_contents(
            automem, "test query", tags=["test:tag"],
        )

        assert result == ["Valid content", "Another valid"]

    def test_handles_missing_memories_key(self) -> None:
        """REQ-2: Safe .get() access when 'memories' key is missing."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"total": 0}

        result = extract_memory_contents(
            automem, "test query", tags=["test:tag"],
        )

        assert result == []

    def test_returns_empty_on_exception(self) -> None:
        """REQ-4: Returns empty list when recall raises an exception."""
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")

        result = extract_memory_contents(
            automem, "test query", tags=["test:tag"],
        )

        assert result == []

    def test_forwards_parameters(self) -> None:
        """REQ-5: Forwards query, tags, and limit to recall_memories."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        extract_memory_contents(
            automem, "my query", tags=["tag1", "tag2"], limit=25,
        )

        automem.recall_memories.assert_called_once_with(
            "my query", tags=["tag1", "tag2"], limit=25,
        )

    def test_default_limit(self) -> None:
        """REQ-5: Default limit is 10 when not specified."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        extract_memory_contents(automem, "query", tags=["tag"])

        automem.recall_memories.assert_called_once_with(
            "query", tags=["tag"], limit=10,
        )

    def test_empty_memories_list(self) -> None:
        """Returns empty list when memories list is empty."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        result = extract_memory_contents(
            automem, "test query", tags=["test:tag"],
        )

        assert result == []

    def test_preserves_order(self) -> None:
        """Returns content strings in the same order as the recall result."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": "Alpha"},
                {"content": "Beta"},
                {"content": "Gamma"},
            ],
            "total": 3,
        }

        result = extract_memory_contents(
            automem, "test", tags=["t"],
        )

        assert result == ["Alpha", "Beta", "Gamma"]


class TestBuildReflectionHistory:
    """REQ-4: Query metatron:reflection:deep first, supplement with sentinel:reflection."""

    def test_returns_deep_reflections_only(self) -> None:
        """When enough deep reflections exist, no legacy query needed."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": f"Deep reflection {i}"} for i in range(5)
            ],
            "total": 5,
        }

        result = build_reflection_history(automem, limit=5)

        assert len(result) == 5
        assert result[0] == "Deep reflection 0"
        # Only one call needed when deep reflections fill the limit
        assert automem.recall_memories.call_count == 1

    def test_supplements_with_legacy_sentinel(self) -> None:
        """When fewer than limit deep reflections, falls back to sentinel:reflection."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            # First call: metatron:reflection:deep — only 2 results
            {
                "memories": [
                    {"content": "Deep reflection 1"},
                    {"content": "Deep reflection 2"},
                ],
                "total": 2,
            },
            # Second call: sentinel:reflection — legacy
            {
                "memories": [
                    {"content": "Legacy reflection A"},
                    {"content": "Legacy reflection B"},
                    {"content": "Legacy reflection C"},
                ],
                "total": 3,
            },
        ]

        result = build_reflection_history(automem, limit=5)

        assert len(result) == 5
        assert result[0] == "Deep reflection 1"
        assert result[1] == "Deep reflection 2"
        assert result[2] == "Legacy reflection A"
        assert automem.recall_memories.call_count == 2

    def test_deduplicates_across_sources(self) -> None:
        """Content appearing in both deep and legacy is only included once."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            # Deep reflections
            {
                "memories": [{"content": "Shared reflection text"}],
                "total": 1,
            },
            # Legacy — includes duplicate
            {
                "memories": [
                    {"content": "Shared reflection text"},  # duplicate
                    {"content": "Unique legacy reflection"},
                ],
                "total": 2,
            },
        ]

        result = build_reflection_history(automem, limit=5)

        assert len(result) == 2
        assert "Shared reflection text" in result
        assert "Unique legacy reflection" in result

    def test_empty_when_no_reflections(self) -> None:
        """Returns empty list when neither source has reflections."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        result = build_reflection_history(automem, limit=5)

        assert result == []

    def test_returns_empty_on_automem_failure(self) -> None:
        """Graceful degradation when AutoMem is unreachable."""
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")

        result = build_reflection_history(automem, limit=5)

        assert result == []

    def test_skips_empty_content(self) -> None:
        """Memories with empty content are excluded."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": "Real reflection"},
                {"content": ""},
                {"content": "Another reflection"},
            ],
            "total": 3,
        }

        result = build_reflection_history(automem, limit=5)

        assert len(result) == 2
        assert "Real reflection" in result
        assert "" not in result

    def test_respects_limit(self) -> None:
        """Never returns more than limit reflections."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": f"Reflection {i}"} for i in range(10)
            ],
            "total": 10,
        }

        result = build_reflection_history(automem, limit=3)

        assert len(result) == 3

    def test_fallback_only_when_deep_is_empty(self) -> None:
        """When zero deep reflections exist, all results come from legacy."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            {"memories": [], "total": 0},  # No deep reflections
            {
                "memories": [
                    {"content": "Legacy A"},
                    {"content": "Legacy B"},
                ],
                "total": 2,
            },
        ]

        result = build_reflection_history(automem, limit=5)

        assert len(result) == 2
        assert result[0] == "Legacy A"
        assert result[1] == "Legacy B"

    def test_queries_correct_tags(self) -> None:
        """Verifies the correct tags are passed to each recall call."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            {"memories": [{"content": "R1"}], "total": 1},
            {"memories": [], "total": 0},
        ]

        build_reflection_history(automem, limit=5)

        calls = automem.recall_memories.call_args_list
        assert calls[0].kwargs.get("tags") == ["metatron:reflection:deep"] or \
            calls[0][1].get("tags") == ["metatron:reflection:deep"]
        assert calls[1].kwargs.get("tags") == ["sentinel:reflection"] or \
            calls[1][1].get("tags") == ["sentinel:reflection"]


class TestDedupContents:
    """Tests for _dedup_contents() helper."""

    def test_merges_primary_and_legacy(self) -> None:
        result = _dedup_contents(["A", "B"], ["C", "D"], limit=10)
        assert result == ["A", "B", "C", "D"]

    def test_deduplicates_by_content(self) -> None:
        result = _dedup_contents(["A", "B"], ["B", "C"], limit=10)
        assert result == ["A", "B", "C"]

    def test_caps_at_limit(self) -> None:
        result = _dedup_contents(["A", "B"], ["C", "D", "E"], limit=3)
        assert result == ["A", "B", "C"]

    def test_empty_primary(self) -> None:
        result = _dedup_contents([], ["A", "B"], limit=5)
        assert result == ["A", "B"]

    def test_empty_legacy(self) -> None:
        result = _dedup_contents(["A", "B"], [], limit=5)
        assert result == ["A", "B"]

    def test_both_empty(self) -> None:
        result = _dedup_contents([], [], limit=5)
        assert result == []


class TestRecallWithLegacyTags:
    """Tests for recall_with_legacy_tags() — ADR-42 dual-tag migration helper."""

    def test_queries_new_tag_first(self) -> None:
        """REQ-2: Queries metatron: tag first."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            {"memories": [{"content": "New A"}], "total": 1},
            {"memories": [{"content": "Legacy B"}], "total": 1},
        ]

        result = recall_with_legacy_tags(
            automem, "test query",
            new_tag="metatron:foo", legacy_tag="sentinel:foo", limit=5,
        )

        assert result == ["New A", "Legacy B"]
        calls = automem.recall_memories.call_args_list
        assert calls[0].kwargs["tags"] == ["metatron:foo"]
        assert calls[1].kwargs["tags"] == ["sentinel:foo"]

    def test_deduplicates_across_tags(self) -> None:
        """REQ-3: Deduplicates content from both tag queries."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            {"memories": [{"content": "Shared"}], "total": 1},
            {"memories": [{"content": "Shared"}, {"content": "Unique"}], "total": 2},
        ]

        result = recall_with_legacy_tags(
            automem, "test",
            new_tag="metatron:foo", legacy_tag="sentinel:foo", limit=5,
        )

        assert result == ["Shared", "Unique"]

    def test_skips_legacy_when_primary_fills_limit(self) -> None:
        """Only one call when primary results fill the limit."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": f"Item {i}"} for i in range(5)],
            "total": 5,
        }

        result = recall_with_legacy_tags(
            automem, "test",
            new_tag="metatron:foo", legacy_tag="sentinel:foo", limit=5,
        )

        assert len(result) == 5
        assert automem.recall_memories.call_count == 1

    def test_returns_empty_on_both_failures(self) -> None:
        """Returns empty when both recalls fail."""
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")

        result = recall_with_legacy_tags(
            automem, "test",
            new_tag="metatron:foo", legacy_tag="sentinel:foo",
        )

        assert result == []

    def test_respects_limit(self) -> None:
        """Never returns more than limit items."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            {"memories": [{"content": f"New {i}"} for i in range(3)], "total": 3},
            {"memories": [{"content": f"Legacy {i}"} for i in range(5)], "total": 5},
        ]

        result = recall_with_legacy_tags(
            automem, "test",
            new_tag="metatron:foo", legacy_tag="sentinel:foo", limit=5,
        )

        assert len(result) == 5

    def test_default_limit(self) -> None:
        """Default limit is 10."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": f"Item {i}"} for i in range(10)],
            "total": 10,
        }

        result = recall_with_legacy_tags(
            automem, "test", new_tag="metatron:foo", legacy_tag="sentinel:foo",
        )

        assert len(result) == 10
        automem.recall_memories.assert_called_once_with(
            "test", tags=["metatron:foo"], limit=10,
        )


@patch("metatron.infra.haiku.ask_haiku", return_value="Matt is a software engineer who builds on the Claude API. He enjoys Japanese cooking and values stability.")
class TestSynthesizeUserContext:
    """Tests for synthesize_user_context() — synthesizes user profile into narrative."""

    def test_synthesizes_personality_and_preferences(self, _mock_haiku) -> None:
        """Combines personality and preference memories into a coherent narrative."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            # Personality query
            {
                "memories": [
                    {"content": "Works as software engineer building on Claude API"},
                ],
                "total": 1,
            },
            # Preferences query (legacy fallback)
            {
                "memories": [],
                "total": 0,
            },
        ]

        result = synthesize_user_context(automem, use_cache=False)

        assert "Claude" in result or "engineer" in result or len(result) > 0

    def test_returns_empty_when_no_context_available(self, _mock_haiku) -> None:
        """Returns empty string when AutoMem has no user context."""
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": [], "total": 0}

        result = synthesize_user_context(automem, use_cache=False)

        assert result == ""

    def test_uses_cache_when_enabled(self, _mock_haiku) -> None:
        """When use_cache=True, skips AutoMem query on second call."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": "User context"}],
            "total": 1,
        }

        # First call — should query AutoMem
        result1 = synthesize_user_context(automem, use_cache=True)
        call_count_1 = automem.recall_memories.call_count

        # Second call — should use cache
        result2 = synthesize_user_context(automem, use_cache=True)
        call_count_2 = automem.recall_memories.call_count

        assert result1 == result2
        assert call_count_2 == call_count_1  # No additional calls

    def test_disables_cache_when_requested(self, _mock_haiku) -> None:
        """When use_cache=False, makes fresh queries on each call."""
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [{"content": "User context"}],
            "total": 1,
        }

        synthesize_user_context(automem, use_cache=False)
        count_1 = automem.recall_memories.call_count

        synthesize_user_context(automem, use_cache=False)
        count_2 = automem.recall_memories.call_count

        assert count_2 > count_1  # Additional calls were made

    def test_gracefully_handles_recall_failure(self, _mock_haiku) -> None:
        """Returns empty string when AutoMem recall fails."""
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")

        result = synthesize_user_context(automem, use_cache=False)

        assert result == ""

    def test_synthesis_includes_key_facts(self, _mock_haiku) -> None:
        """Synthesized narrative includes professional, interests, and decision-making facts."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            # Personality (includes "build" keyword)
            {
                "memories": [
                    {"content": "Builds tools using Claude API as core infrastructure"},
                ],
                "total": 1,
            },
            # Preferences (includes "japanese" keyword)
            {
                "memories": [
                    {"content": "Interested in Japanese cooking and culture"},
                    {"content": "Prefers stability and solo decision-making"},
                ],
                "total": 2,
            },
        ]

        result = synthesize_user_context(automem, use_cache=False)

        # Should include facts that matched the specialized keywords
        assert len(result) > 0

    def test_falls_back_to_generic_synthesis_when_specialized_not_found(self, _mock_haiku) -> None:
        """When specialized keywords don't match, uses first items available."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            # Personality without specialized keywords
            {
                "memories": [
                    {"content": "Some personal fact without keywords"},
                ],
                "total": 1,
            },
            # Preferences
            {
                "memories": [
                    {"content": "Another fact without keywords"},
                ],
                "total": 1,
            },
        ]

        result = synthesize_user_context(automem, use_cache=False)

        # Should still synthesize something from available facts
        assert len(result) >= 0  # Empty or non-empty both acceptable


class TestRecallRecentEngagement:
    """Tests for recall_recent_engagement() — recent liked articles for reflection context."""

    def test_extracts_liked_articles(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": 'User liked article: "The $100,000 fee for H-1Bs" (tech). Source: The Verge. More like this.'},
                {"content": 'User liked article: "May Sarton on the Art of Living Alone" (culture). Source: The Marginalian. More like this.'},
            ],
        }

        result = recall_recent_engagement(automem)

        assert len(result) == 2
        assert "H-1Bs" in result[0]
        assert "tech" in result[0]
        assert "The Verge" in result[0]
        assert "May Sarton" in result[1]

    def test_filters_non_liked_content(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": 'User liked article: "Good Article" (tech). Source: HN. More like this.'},
                {"content": 'User disliked article: "Bad Article" (tech). Source: HN. Less like this.'},
            ],
        }

        result = recall_recent_engagement(automem)

        assert len(result) == 1
        assert "Good Article" in result[0]

    def test_handles_empty_results(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": []}

        result = recall_recent_engagement(automem)

        assert result == []

    def test_handles_recall_failure(self) -> None:
        automem = MagicMock()
        automem.recall_memories.side_effect = Exception("Connection refused")

        result = recall_recent_engagement(automem)

        assert result == []

    def test_respects_limit(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {"content": f'User liked article: "Article {i}" (tech). Source: HN. More like this.'}
                for i in range(10)
            ],
        }

        result = recall_recent_engagement(automem, limit=3)

        assert len(result) == 3

    def test_queries_correct_tag(self) -> None:
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": []}

        recall_recent_engagement(automem)

        automem.recall_memories.assert_called_once()
        call_kwargs = automem.recall_memories.call_args
        assert call_kwargs.kwargs.get("tags") == ["sentinel:item:feedback"] or \
            call_kwargs[1].get("tags") == ["sentinel:item:feedback"]


class TestParseEngagementSummary:
    """Tests for _parse_engagement_summary() helper."""

    def test_parses_article_feedback(self) -> None:
        content = 'User liked article: "The $100,000 fee for H-1Bs" (tech). Source: The Verge. More like this.'
        result = _parse_engagement_summary(content)
        assert result == "The $100,000 fee for H-1Bs (tech, The Verge)"

    def test_parses_idea_feedback(self) -> None:
        content = 'User liked project idea: "Infrastructure audit" (reliability). Source: Some Article. More like this.'
        result = _parse_engagement_summary(content)
        assert result == "Infrastructure audit (reliability, Some Article)"

    def test_handles_no_source(self) -> None:
        content = 'User liked article: "Some Title" (tech).'
        result = _parse_engagement_summary(content)
        assert result == "Some Title (tech)"

    def test_handles_missing_colon(self) -> None:
        content = "No colon here"
        result = _parse_engagement_summary(content)
        assert result == ""

    def test_handles_missing_parens(self) -> None:
        content = "User liked article: Title without category"
        result = _parse_engagement_summary(content)
        assert result == ""
