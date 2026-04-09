"""Metatron — news curation and personality system."""

__version__ = "0.1.0"

from metatron.config import ConfigError, MetatronConfig, SlackChannelConfig
from metatron.domain.context import extract_memory_contents
from metatron.domain.feed_filters import filter_previously_shown, filter_recent
from metatron.infra.automem import AutoMemClient, create_automem_client
from metatron.infra.feeds import FeedFetcher, create_feed_fetcher
from metatron.infra.github import GitHubClient, create_github_client
from metatron.pipelines import (
    CheckinPrepareResult,
    MetaReflectPrepareResult,
    PrepareResult,
    GitHubScanResult,
    LearnPrepareResult,
    build_checkin_context,
    build_meta_reflection_context,
    build_learn_context,
    run_prepare,
    run_github_scan,
)

__all__ = [
    "__version__",
    "AutoMemClient",
    "CheckinPrepareResult",
    "ConfigError",
    "PrepareResult",
    "extract_memory_contents",
    "FeedFetcher",
    "GitHubClient",
    "GitHubScanResult",
    "LearnPrepareResult",
    "MetaReflectPrepareResult",
    "MetatronConfig",
    "SlackChannelConfig",
    "create_automem_client",
    "create_feed_fetcher",
    "create_github_client",
    "filter_previously_shown",
    "filter_recent",
    "run_prepare",
    "run_github_scan",
    "build_checkin_context",
    "build_learn_context",
    "build_meta_reflection_context",
]
