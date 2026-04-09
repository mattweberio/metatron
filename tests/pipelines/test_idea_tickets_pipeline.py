"""Tests for the idea tickets pipeline."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from metatron.pipelines.idea_tickets import (
    IdeaTicketsResult,
    TicketDraft,
    _has_existing_draft,
    _parse_ticket_json,
    _recall_liked_ideas,
    generate_idea_ticket_drafts,
    run_idea_ticket_generation,
)


# ---------------------------------------------------------------------------
# _parse_ticket_json
# ---------------------------------------------------------------------------


class TestParseTicketJson:
    def _valid(self) -> dict:
        return {
            "title": "Add rate limiting to the API",
            "description": "Prevents abuse by capping requests per minute.",
            "acceptance_criteria": ["Returns 429 on limit exceed", "Configurable limit"],
            "complexity": "M",
        }

    def test_parses_valid_json(self):
        raw = json.dumps(self._valid())
        result = _parse_ticket_json(raw)
        assert result is not None
        assert result["title"] == "Add rate limiting to the API"
        assert result["complexity"] == "M"

    def test_strips_markdown_fences(self):
        inner = json.dumps(self._valid())
        raw = f"```json\n{inner}\n```"
        result = _parse_ticket_json(raw)
        assert result is not None
        assert result["title"] == "Add rate limiting to the API"

    def test_strips_plain_code_fences(self):
        inner = json.dumps(self._valid())
        raw = f"```\n{inner}\n```"
        result = _parse_ticket_json(raw)
        assert result is not None

    def test_extracts_json_from_mixed_content(self):
        raw = "Here is the ticket:\n" + json.dumps(self._valid()) + "\nEnd."
        result = _parse_ticket_json(raw)
        assert result is not None
        assert result["complexity"] == "M"

    def test_returns_none_on_invalid_json(self):
        result = _parse_ticket_json("not json at all")
        assert result is None

    def test_returns_none_missing_title(self):
        data = self._valid()
        del data["title"]
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_returns_none_missing_description(self):
        data = self._valid()
        del data["description"]
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_returns_none_missing_acceptance_criteria(self):
        data = self._valid()
        del data["acceptance_criteria"]
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_returns_none_missing_complexity(self):
        data = self._valid()
        del data["complexity"]
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_returns_none_when_acceptance_criteria_not_list(self):
        data = self._valid()
        data["acceptance_criteria"] = "just a string"
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_returns_none_on_invalid_complexity(self):
        data = self._valid()
        data["complexity"] = "XL"
        result = _parse_ticket_json(json.dumps(data))
        assert result is None

    def test_accepts_all_valid_complexities(self):
        for c in ("S", "M", "L"):
            data = self._valid()
            data["complexity"] = c
            result = _parse_ticket_json(json.dumps(data))
            assert result is not None, f"Complexity {c} should be valid"

    def test_returns_none_on_empty_string(self):
        result = _parse_ticket_json("")
        assert result is None


# ---------------------------------------------------------------------------
# _recall_liked_ideas
# ---------------------------------------------------------------------------


class TestRecallLikedIdeas:
    def _make_idea_memory(self, mem_id: str, signal: str = "positive") -> dict:
        return {
            "id": mem_id,
            "content": f"Cool project idea #{mem_id}",
            "metadata": {"signal": signal, "category": "idea"},
        }

    def test_returns_positive_idea_memories(self):
        automem = MagicMock()
        idea = self._make_idea_memory("id-1")
        automem.recall_memories.return_value = {"memories": [idea]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 1
        assert result[0]["id"] == "id-1"

    def test_deduplicates_across_tags(self):
        automem = MagicMock()
        idea = self._make_idea_memory("id-dup")
        # All 3 tag queries return the same memory
        automem.recall_memories.return_value = {"memories": [idea]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 1

    def test_excludes_non_positive_signals(self):
        automem = MagicMock()
        disliked = self._make_idea_memory("id-2", signal="negative")
        automem.recall_memories.return_value = {"memories": [disliked]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 0

    def test_excludes_non_idea_category(self):
        automem = MagicMock()
        article = {
            "id": "id-3",
            "content": "Some article",
            "metadata": {"signal": "positive", "category": "tech"},
        }
        automem.recall_memories.return_value = {"memories": [article]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 0

    def test_accepts_thumbs_up_signal(self):
        automem = MagicMock()
        idea = self._make_idea_memory("id-4")
        idea["metadata"]["signal"] = "thumbs-up"
        automem.recall_memories.return_value = {"memories": [idea]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 1

    def test_accepts_liked_signal(self):
        automem = MagicMock()
        idea = self._make_idea_memory("id-5")
        idea["metadata"]["signal"] = "liked"
        automem.recall_memories.return_value = {"memories": [idea]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 1

    def test_accepts_idea_in_type_field(self):
        automem = MagicMock()
        mem = {
            "id": "id-6",
            "content": "Type-based idea",
            "metadata": {"signal": "positive", "type": "project-idea", "category": "tech"},
        }
        automem.recall_memories.return_value = {"memories": [mem]}
        result = _recall_liked_ideas(automem, days=14)
        assert len(result) == 1

    def test_returns_empty_when_no_results(self):
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": []}
        result = _recall_liked_ideas(automem, days=14)
        assert result == []


# ---------------------------------------------------------------------------
# _has_existing_draft
# ---------------------------------------------------------------------------


class TestHasExistingDraft:
    def test_returns_true_when_draft_exists(self):
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {
                    "id": "draft-1",
                    "content": "Ticket draft",
                    "metadata": {"source_idea_id": "idea-abc"},
                }
            ]
        }
        assert _has_existing_draft(automem, "idea-abc") is True

    def test_returns_false_when_no_draft(self):
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": []}
        assert _has_existing_draft(automem, "idea-xyz") is False

    def test_returns_false_when_source_id_differs(self):
        automem = MagicMock()
        automem.recall_memories.return_value = {
            "memories": [
                {
                    "id": "draft-2",
                    "content": "Ticket draft",
                    "metadata": {"source_idea_id": "idea-other"},
                }
            ]
        }
        assert _has_existing_draft(automem, "idea-mine") is False

    def test_queries_correct_tag(self):
        automem = MagicMock()
        automem.recall_memories.return_value = {"memories": []}
        _has_existing_draft(automem, "some-id")
        call_kwargs = automem.recall_memories.call_args[1]
        assert "metatron:idea-ticket-draft" in call_kwargs.get("tags", [])


# ---------------------------------------------------------------------------
# generate_idea_ticket_drafts
# ---------------------------------------------------------------------------


def _make_idea(idea_id: str = "idea-1") -> dict:
    return {
        "id": idea_id,
        "content": "Build a project dashboard with metrics and charts",
        "metadata": {"signal": "positive", "category": "idea"},
    }


def _valid_ticket() -> dict:
    return {
        "title": "Build project dashboard",
        "description": "A dashboard showing key project metrics.",
        "acceptance_criteria": ["Shows live metrics", "Renders charts", "Mobile-friendly"],
        "complexity": "L",
    }


class TestGenerateIdeaTicketDrafts:
    def test_returns_empty_result_when_no_ideas(self):
        automem = MagicMock()
        with patch(
            "metatron.pipelines.idea_tickets._recall_liked_ideas", return_value=[]
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.drafted == 0
        assert result.skipped == 0
        assert result.failed == 0

    def test_happy_path_drafts_one_ticket(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "draft-99"}
        automem.associate_memories.return_value = True

        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            result = generate_idea_ticket_drafts(automem)

        assert result.drafted == 1
        assert result.failed == 0
        assert len(result.drafts) == 1
        assert result.drafts[0].title == "Build project dashboard"
        assert result.drafts[0].complexity == "L"
        assert result.drafts[0].source_idea_id == "idea-1"
        assert result.drafts[0].draft_memory_id == "draft-99"

    def test_skips_idea_with_existing_draft(self):
        automem = MagicMock()
        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=True
            ),
        ):
            result = generate_idea_ticket_drafts(automem)

        assert result.drafted == 0
        assert result.skipped == 1

    def test_skips_idea_with_empty_content(self):
        automem = MagicMock()
        no_content = {"id": "id-empty", "content": "", "metadata": {}}
        with patch(
            "metatron.pipelines.idea_tickets._recall_liked_ideas",
            return_value=[no_content],
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.skipped == 1
        assert result.drafted == 0

    def test_counts_failure_when_haiku_returns_none(self):
        automem = MagicMock()
        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch("metatron.pipelines.idea_tickets.ask_haiku", return_value=None),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.failed == 1
        assert result.drafted == 0

    def test_counts_failure_when_haiku_returns_invalid_json(self):
        automem = MagicMock()
        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value="this is not json",
            ),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.failed == 1

    def test_counts_failure_when_store_returns_none(self):
        automem = MagicMock()
        automem.store_memory.return_value = None

        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.failed == 1
        assert result.drafted == 0

    def test_recall_failure_sets_error(self):
        automem = MagicMock()
        with patch(
            "metatron.pipelines.idea_tickets._recall_liked_ideas",
            side_effect=RuntimeError("connection refused"),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.error is not None
        assert "Recall failed" in result.error

    def test_association_failure_does_not_crash(self):
        """Failed associate_memories should not block the draft from being counted."""
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "draft-77"}
        automem.associate_memories.return_value = None  # failure

        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea()],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.drafted == 1  # still drafted, association is best-effort

    def test_processes_multiple_ideas(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "draft-x"}
        automem.associate_memories.return_value = True

        ideas = [_make_idea("idea-a"), _make_idea("idea-b"), _make_idea("idea-c")]
        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=ideas,
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            result = generate_idea_ticket_drafts(automem)
        assert result.drafted == 3

    def test_stores_with_correct_tags_and_metadata(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "draft-meta"}
        automem.associate_memories.return_value = True

        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea("idea-meta")],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            generate_idea_ticket_drafts(automem)

        call_kwargs = automem.store_memory.call_args[1]
        assert "metatron:idea-ticket-draft" in call_kwargs["tags"]
        meta = call_kwargs["metadata"]
        assert meta["source_idea_id"] == "idea-meta"
        assert meta["complexity"] == "L"
        assert isinstance(meta["acceptance_criteria"], list)

    def test_associates_draft_derived_from_source(self):
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "draft-assoc"}
        automem.associate_memories.return_value = True

        with (
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas",
                return_value=[_make_idea("source-idea")],
            ),
            patch(
                "metatron.pipelines.idea_tickets._has_existing_draft", return_value=False
            ),
            patch(
                "metatron.pipelines.idea_tickets.ask_haiku",
                return_value=json.dumps(_valid_ticket()),
            ),
        ):
            generate_idea_ticket_drafts(automem)

        automem.associate_memories.assert_called_once()
        assoc_kwargs = automem.associate_memories.call_args[1]
        assert assoc_kwargs["source_id"] == "draft-assoc"
        assert assoc_kwargs["target_id"] == "source-idea"
        assert assoc_kwargs["relation"] == "DERIVED_FROM"


# ---------------------------------------------------------------------------
# run_idea_ticket_generation
# ---------------------------------------------------------------------------


class TestRunIdeaTicketGeneration:
    def test_wires_automem_and_delegates(self):
        config = MagicMock()
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "run-draft"}
        automem.associate_memories.return_value = True

        with (
            patch(
                "metatron.pipelines.idea_tickets.create_automem_client",
                return_value=automem,
            ),
            patch(
                "metatron.pipelines.idea_tickets._recall_liked_ideas", return_value=[]
            ),
        ):
            result = run_idea_ticket_generation(config)

        assert isinstance(result, IdeaTicketsResult)
        assert result.drafted == 0
