"""Tests for domain models — REQ-11."""

from __future__ import annotations

from datetime import datetime, timezone

from metatron.models import CuratedItem, DigestResult, FeedItem, ProjectIdea


class TestFeedItem:
    """REQ-11: FeedItem dataclass matches sentinel models.py."""

    def test_feeditem_construction(self) -> None:
        item = FeedItem(
            title="Test Article",
            url="https://example.com/article",
            summary="A test article",
            source="Test Source",
            category="tech",
            published=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        assert item.title == "Test Article"
        assert item.url == "https://example.com/article"
        assert item.summary == "A test article"
        assert item.source == "Test Source"
        assert item.category == "tech"
        assert item.published == datetime(2026, 1, 1, tzinfo=timezone.utc)

    def test_feeditem_fetched_at_default(self) -> None:
        item = FeedItem(
            title="t", url="u", summary="s", source="src", category="c", published=None
        )
        assert isinstance(item.fetched_at, datetime)

    def test_feeditem_published_nullable(self) -> None:
        item = FeedItem(
            title="t", url="u", summary="s", source="src", category="c", published=None
        )
        assert item.published is None


class TestCuratedItem:
    """REQ-11: CuratedItem dataclass."""

    def test_curateditem_construction(self) -> None:
        item = CuratedItem(
            title="Curated",
            url="https://example.com",
            summary="Summary",
            category="tech",
            source="HN",
            interest_score=0.85,
            tags=["ai", "ml"],
        )
        assert item.interest_score == 0.85
        assert item.tags == ["ai", "ml"]

    def test_curateditem_tags_default(self) -> None:
        item = CuratedItem(
            title="t", url="u", summary="s", category="c", source="src", interest_score=0.5
        )
        assert item.tags == []


class TestProjectIdea:
    """REQ-11: ProjectIdea dataclass."""

    def test_projectidea_construction(self) -> None:
        idea = ProjectIdea(
            title="Cool Project",
            description="Build something cool",
            category="ai",
            inspired_by="article-x",
            tags=["nlp"],
            complexity="high",
        )
        assert idea.title == "Cool Project"
        assert idea.complexity == "high"

    def test_projectidea_defaults(self) -> None:
        idea = ProjectIdea(
            title="t", description="d", category="c", inspired_by="i"
        )
        assert idea.tags == []
        assert idea.complexity == "medium"


class TestDigestResult:
    """REQ-11: DigestResult dataclass with empty defaults."""

    def test_digestresult_defaults(self) -> None:
        result = DigestResult()
        assert result.items == []
        assert result.project_ideas == []
        assert result.reflection == ""
        assert result.curation_context == ""
        assert result.raw_claude_output == ""

    def test_digestresult_with_items(self) -> None:
        item = CuratedItem(
            title="t", url="u", summary="s", category="c", source="src", interest_score=0.9
        )
        result = DigestResult(items=[item], reflection="Good digest")
        assert len(result.items) == 1
        assert result.reflection == "Good digest"
