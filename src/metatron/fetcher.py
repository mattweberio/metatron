"""Fetch a single RSS/Atom feed and produce article candidates.

Two-stage:
  1. ``parse_feed(url)`` — grab the feed XML, parse with feedparser, return
     a list of lightweight item dicts (title, summary, source url, source
     name, published).
  2. ``enrich_article(item)`` — fetch the article HTML and extract clean
     body text with trafilatura. Returns the item dict with ``body`` set.

Body extraction is opt-in per article (the dedup pipeline calls it only
when the cheap layers can't decide). Bandwidth-conscious.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import feedparser
import requests
import trafilatura

logger = logging.getLogger(__name__)


@dataclass
class FetchedItem:
    title: str
    source_url: str
    summary: str
    source: str
    published: datetime | None
    body: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "source_url": self.source_url,
            "summary": self.summary,
            "source": self.source,
            "published": self.published.isoformat() if self.published else None,
            "body": self.body,
        }


class FeedFetchError(Exception):
    """Raised when a feed cannot be retrieved or parsed."""


def parse_feed(url: str, *, source_name: str | None = None, timeout: float = 30.0) -> list[FetchedItem]:
    """Fetch and parse one RSS/Atom feed. Raises ``FeedFetchError`` on failure."""
    try:
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "metatron/0.2 (+https://github.com/anthropic/metatron)"},
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        raise FeedFetchError(f"HTTP error for {url}: {e}") from e

    parsed = feedparser.parse(resp.content)
    if parsed.bozo and not parsed.entries:
        raise FeedFetchError(f"Feed parse failed for {url}: {parsed.bozo_exception}")

    feed_title = parsed.feed.get("title", "") if hasattr(parsed, "feed") else ""
    source = source_name or feed_title or _host_of(url)

    out: list[FetchedItem] = []
    for entry in parsed.entries:
        link = entry.get("link", "").strip()
        if not link:
            continue
        title = (entry.get("title") or "").strip()
        summary = (entry.get("summary") or entry.get("description") or "").strip()
        published = _parse_entry_date(entry)
        out.append(
            FetchedItem(
                title=title,
                source_url=link,
                summary=_strip_html(summary),
                source=source,
                published=published,
            )
        )
    return out


def enrich_article(item: FetchedItem, *, timeout: float = 15.0) -> FetchedItem:
    """Fetch the article page and extract clean body text.

    On any failure, returns ``item`` with body left as-is (likely empty).
    We don't want one bad page to poison the whole poll loop, so the only
    surfacing here is a log line — the dedup pipeline gracefully handles
    missing bodies by leaning on title/summary.
    """
    try:
        downloaded = trafilatura.fetch_url(item.source_url, no_ssl=False)
        if not downloaded:
            return item
        text = trafilatura.extract(
            downloaded,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
            no_fallback=False,
        )
        if text:
            item.body = text.strip()
    except Exception as e:
        logger.debug("body extraction failed for %s: %s", item.source_url, e)
    return item


def _parse_entry_date(entry: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        tm = entry.get(key)
        if tm:
            try:
                return datetime(*tm[:6], tzinfo=timezone.utc)
            except (TypeError, ValueError):
                continue
    return None


_TAG_RE = None


def _strip_html(text: str) -> str:
    global _TAG_RE
    import re

    if _TAG_RE is None:
        _TAG_RE = re.compile(r"<[^>]+>")
    return _TAG_RE.sub("", text).strip()


def _host_of(url: str) -> str:
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return ""
