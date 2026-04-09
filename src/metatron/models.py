"""Metatron domain models — unchanged from sentinel models.py."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class FeedItem:
    title: str
    url: str
    summary: str
    source: str
    category: str
    published: datetime | None
    fetched_at: datetime = field(default_factory=_utcnow)


@dataclass
class CuratedItem:
    title: str
    url: str
    summary: str
    category: str
    source: str
    interest_score: float
    tags: list[str] = field(default_factory=list)


@dataclass
class ProjectIdea:
    title: str
    description: str
    category: str
    inspired_by: str
    tags: list[str] = field(default_factory=list)
    complexity: str = "medium"


@dataclass
class DigestResult:
    items: list[CuratedItem] = field(default_factory=list)
    project_ideas: list[ProjectIdea] = field(default_factory=list)
    reflection: str = ""
    curation_context: str = ""
    raw_claude_output: str = ""


@dataclass
class RepoSummary:
    """GitHub repository summary from gh CLI scan."""

    name: str
    description: str
    language: str
    last_pushed: str
    topics: list[str] = field(default_factory=list)
    readme_excerpt: str = ""
    recent_commits: list[str] = field(default_factory=list)
