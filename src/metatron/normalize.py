"""URL and title normalization for the first layers of dedup.

Cheap pure functions. Catches the easy duplicates (same article, different
tracking params; same article syndicated with different ?utm_*; "BREAKING:"
prefixed reprints) without any LLM calls.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_TRACKING_PARAM_PREFIXES = (
    "utm_",
    "ga_",
    "mc_",
    "_hs",
    "hsa_",
    "matomo_",
    "pk_",
    "fb_",
)
_TRACKING_PARAM_EXACT = {
    "fbclid",
    "gclid",
    "msclkid",
    "dclid",
    "yclid",
    "twclid",
    "igshid",
    "mkt_tok",
    "ref",
    "ref_src",
    "ref_url",
    "source",
    "src",
    "amp",
    "share",
    "from",
    "feed",
}


def canonicalize_url(url: str) -> str:
    """Return a stable canonical form of an article URL.

    Operations:
      - lowercase the scheme and host
      - drop www. prefix from host
      - drop default port for http/https
      - drop fragment
      - drop tracking query params (utm_*, fbclid, etc.)
      - sort remaining query params for stability
      - strip trailing slash on non-empty paths
    """
    if not url:
        return ""
    parts = urlsplit(url.strip())

    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    netloc = host
    if parts.port and not (
        (scheme == "http" and parts.port == 80)
        or (scheme == "https" and parts.port == 443)
    ):
        netloc = f"{host}:{parts.port}"

    path = parts.path
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]

    kept_params = []
    for key, value in parse_qsl(parts.query, keep_blank_values=False):
        k = key.lower()
        if k in _TRACKING_PARAM_EXACT:
            continue
        if any(k.startswith(p) for p in _TRACKING_PARAM_PREFIXES):
            continue
        kept_params.append((key, value))
    kept_params.sort()
    query = urlencode(kept_params)

    return urlunsplit((scheme, netloc, path, query, ""))


_TITLE_PUNCT_RE = re.compile(r"[^\w\s]")
_TITLE_WS_RE = re.compile(r"\s+")
_TITLE_PREFIX_RE = re.compile(
    r"^\s*(breaking|exclusive|update(d)?|analysis|opinion|video|live|watch)"
    r"\s*[:\-—–]\s*",
    re.IGNORECASE,
)


def normalize_title(title: str) -> str:
    """Return a normalized title suitable for fingerprint comparison.

    Lowercase, drop punctuation, collapse whitespace, strip common newsroom
    prefixes ("BREAKING: ", "UPDATE -", etc.).
    """
    if not title:
        return ""
    s = title.strip()
    # Repeatedly strip prefixes (some titles have stacked "BREAKING: UPDATE: ...")
    while True:
        m = _TITLE_PREFIX_RE.match(s)
        if not m:
            break
        s = s[m.end() :]
    s = s.lower()
    s = _TITLE_PUNCT_RE.sub(" ", s)
    s = _TITLE_WS_RE.sub(" ", s).strip()
    return s


_TOKEN_RE = re.compile(r"\w+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "by", "from", "with", "as",
    "and", "or", "but", "if", "than", "then", "that", "this", "these",
    "those", "it", "its", "into", "over", "after", "before", "about",
    "up", "down", "out", "off", "via", "vs", "v",
}


def tokenize(text: str) -> set[str]:
    """Return a set of meaningful tokens for cheap overlap comparison."""
    if not text:
        return set()
    return {t for t in (m.group(0).lower() for m in _TOKEN_RE.finditer(text)) if t not in _STOPWORDS and len(t) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity between two token sets. 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
