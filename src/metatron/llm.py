"""Anthropic Sonnet wrapper for the dedup tiebreaker.

Single job: given two articles that look like they might be about the same
story (passed the cheap layers' threshold but aren't slam-dunk dupes),
decide if they really are the same.

The wrapper is optional. When no API key is configured, ``SameStoryJudge``
returns ``UNDECIDED`` for every pair — callers treat that as "different
stories" to avoid silently merging things.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

import anthropic

logger = logging.getLogger(__name__)


class Verdict(str, Enum):
    SAME = "same"
    DIFFERENT = "different"
    UNDECIDED = "undecided"


@dataclass
class JudgmentInput:
    title_a: str
    body_a: str
    source_a: str
    title_b: str
    body_b: str
    source_b: str


class SameStoryJudge:
    """Calls Claude Sonnet to decide if two articles cover the same story."""

    DEFAULT_MODEL = "claude-sonnet-4-6"

    def __init__(self, api_key: str | None, *, model: str | None = None) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model or self.DEFAULT_MODEL
        self._client: anthropic.Anthropic | None = None
        if self.api_key:
            self._client = anthropic.Anthropic(api_key=self.api_key)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def judge(self, candidate: JudgmentInput) -> Verdict:
        """Return SAME / DIFFERENT / UNDECIDED. Never raises."""
        if self._client is None:
            return Verdict.UNDECIDED
        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=200,
                system=_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": _format_user_prompt(candidate),
                    }
                ],
            )
        except anthropic.APIError as e:
            logger.warning("Sonnet tiebreaker API error: %s", e)
            return Verdict.UNDECIDED

        text = _extract_text(response)
        return _parse_verdict(text)


_SYSTEM_PROMPT = """\
You are a news deduplication arbiter. Two news articles will be provided.
Decide whether they are reporting on the SAME specific story (the same
event, the same announcement, the same incident) or are simply about a
similar topic.

"Same story" means a reader who saw one would not need to read the other —
they cover the same underlying news. Two articles about Apple earnings on
different days, or about different products, are DIFFERENT. Two articles
covering the same earnings release from different outlets are SAME.

Respond with ONLY a JSON object:
{"verdict": "same" | "different", "reason": "one short sentence"}
"""


def _format_user_prompt(c: JudgmentInput) -> str:
    body_a = (c.body_a or c.title_a)[:1200]
    body_b = (c.body_b or c.title_b)[:1200]
    return (
        f"Article A (from {c.source_a}):\n"
        f"Title: {c.title_a}\n"
        f"Body: {body_a}\n\n"
        f"Article B (from {c.source_b}):\n"
        f"Title: {c.title_b}\n"
        f"Body: {body_b}\n"
    )


def _extract_text(response: Any) -> str:
    try:
        parts = response.content
        if not parts:
            return ""
        first = parts[0]
        if hasattr(first, "text"):
            return first.text
    except Exception:
        pass
    return ""


_JSON_BLOCK_RE = re.compile(r"\{[^}]*\}", re.DOTALL)


def _parse_verdict(text: str) -> Verdict:
    if not text:
        return Verdict.UNDECIDED
    match = _JSON_BLOCK_RE.search(text)
    payload = match.group(0) if match else text
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return Verdict.UNDECIDED
    verdict = str(data.get("verdict", "")).strip().lower()
    if verdict == "same":
        return Verdict.SAME
    if verdict == "different":
        return Verdict.DIFFERENT
    return Verdict.UNDECIDED
