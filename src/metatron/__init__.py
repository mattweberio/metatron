"""Metatron — multi-project RSS feed manager with cross-outlet deduplication."""

__version__ = "0.2.0"

from metatron.config import (
    ApiConfig,
    ConfigError,
    DatabaseConfig,
    LlmConfig,
    MetatronConfig,
    PollerConfig,
)
from metatron.db import Database
from metatron.dedup import DedupConfig, DedupDecision, decide
from metatron.llm import JudgmentInput, SameStoryJudge, Verdict
from metatron.normalize import canonicalize_url, jaccard, normalize_title, tokenize
from metatron.poller import Poller, poll_one_feed, refresh_project_now

__all__ = [
    "__version__",
    "ApiConfig",
    "ConfigError",
    "Database",
    "DatabaseConfig",
    "DedupConfig",
    "DedupDecision",
    "JudgmentInput",
    "LlmConfig",
    "MetatronConfig",
    "Poller",
    "PollerConfig",
    "SameStoryJudge",
    "Verdict",
    "canonicalize_url",
    "decide",
    "jaccard",
    "normalize_title",
    "poll_one_feed",
    "refresh_project_now",
    "tokenize",
]
