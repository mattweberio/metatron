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
from metatron.dedup import (
    BatchPlan,
    CheapDecision,
    DedupConfig,
    build_batch_plan,
    cheap_decide,
    run_batch,
)
from metatron.llm import BatchJudge, ClusterGroup, ClusterItem
from metatron.normalize import canonicalize_url, jaccard, normalize_title, tokenize
from metatron.poller import Poller, poll_feeds, refresh_project_now

__all__ = [
    "__version__",
    "ApiConfig",
    "BatchJudge",
    "BatchPlan",
    "CheapDecision",
    "ClusterGroup",
    "ClusterItem",
    "ConfigError",
    "Database",
    "DatabaseConfig",
    "DedupConfig",
    "LlmConfig",
    "MetatronConfig",
    "Poller",
    "PollerConfig",
    "build_batch_plan",
    "canonicalize_url",
    "cheap_decide",
    "jaccard",
    "normalize_title",
    "poll_feeds",
    "refresh_project_now",
    "run_batch",
    "tokenize",
]
