"""Metatron CLI entry point — dispatches to pipeline modules."""

from __future__ import annotations

import argparse
import logging
import sys
from metatron.config import ConfigError, MetatronConfig
from metatron.pipelines.checkin import build_checkin_context
from metatron.pipelines.digest import PrepareResult, run_prepare
from metatron.pipelines.feedback_analysis import run_feedback_analysis
from metatron.pipelines.github_scan import run_github_scan
from metatron.pipelines.idea_tickets import run_idea_ticket_generation
from metatron.pipelines.learn import build_learn_context
from metatron.pipelines.meta_reflect import load_feeds, build_meta_reflection_context
from metatron.pipelines.metime import build_metime_context
from metatron.pipelines.self_audit import build_audit_context
from metatron.infra.orchestrator import emit_pipeline_event

logger = logging.getLogger("metatron.cli")

# Hardcoded fallback — used only if feeds.json is missing or unreadable.
_FALLBACK_FEEDS: list[dict] = [
    {"name": "Hacker News", "url": "https://hnrss.org/frontpage", "category": "tech"},
    {"name": "Ars Technica", "url": "https://feeds.arstechnica.com/arstechnica/index", "category": "tech"},
    {"name": "The Verge", "url": "https://www.theverge.com/rss/index.xml", "category": "tech"},
    {"name": "TechCrunch AI", "url": "https://techcrunch.com/category/artificial-intelligence/feed/", "category": "ai"},
    {"name": "MIT Tech Review", "url": "https://www.technologyreview.com/feed/", "category": "ai"},
    {"name": "Dev.to", "url": "https://dev.to/feed", "category": "dev"},
    {"name": "Paul Graham", "url": "https://program247365.github.io/paulgraham-rss/rss.xml", "category": "writing", "filter_hours": 720},
    {"name": "Stratechery", "url": "https://stratechery.com/feed/", "category": "writing", "filter_hours": 168},
]


def _get_feeds() -> list[dict]:
    """Load feeds from feeds.json, falling back to hardcoded list."""
    feeds = load_feeds()
    if feeds:
        enabled = [f for f in feeds if f.get("enabled", True)]
        logger.info(f"Loaded {len(enabled)} enabled feeds from feeds.json")
        return enabled
    logger.warning("feeds.json not found or empty, using fallback feed list")
    return _FALLBACK_FEEDS



def main(args: list[str] | None = None) -> None:
    """CLI entry point. Parses args, loads config, dispatches to pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Metatron — news curation and personality system")
    parser.add_argument("--prepare", action="store_true", help="Gather/prepare digest data — output JSON for Cortex signal")
    parser.add_argument("--prepare-checkin", action="store_true", help="Gather check-in context — output JSON for Cortex signal")
    parser.add_argument("--prepare-learn", action="store_true", help="Gather learning context — output JSON for Cortex signal")
    parser.add_argument("--github", action="store_true", help="Scan GitHub repos")
    parser.add_argument("--prepare-meta-reflect", action="store_true", help="Gather meta-reflection context — output JSON for Cortex signal")
    parser.add_argument("--prepare-audit", action="store_true", help="Gather self-audit context — output JSON for Cortex signal")
    parser.add_argument("--prepare-metime", action="store_true", help="Gather creative reading material — output JSON for Cortex writing signal")
    parser.add_argument("--feedback-analysis", action="store_true", help="Run weekly feedback analysis (preference drift, engagement rates)")
    parser.add_argument("--idea-tickets", action="store_true", help="Generate ticket drafts from liked project ideas (runs after digest)")

    parsed = parser.parse_args(args)

    # Check if any command was given
    has_command = any([
        parsed.prepare, parsed.prepare_checkin, parsed.prepare_learn,
        parsed.github, parsed.prepare_meta_reflect, parsed.prepare_audit,
        parsed.prepare_metime, parsed.feedback_analysis, parsed.idea_tickets,
    ])
    if not has_command:
        parser.print_help()
        return

    try:
        config = MetatronConfig.from_env()
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        sys.exit(1)

    feeds = _get_feeds()

    if parsed.prepare:
        import json as _json
        result = run_prepare(config, feeds=feeds)
        if result.error:
            logger.error(f"Prepare failed: {result.error}")
            sys.exit(1)
        # Output JSON to stdout for piping to Cortex signal
        payload = {
            "type": "digest-prepared",
            "date": result.date,
            "articles": result.articles,
            "article_count": result.article_count,
            "context": result.context,
            "feedback_context": result.feedback_context,
            "previous_ideas": result.previous_ideas,
            "cortex_goals": result.cortex_goals,
            "channels": result.channels,
        }
        # Include curation goal ID for explicit signal-to-goal binding
        if result.curation_goal_id:
            payload["goalId"] = result.curation_goal_id
        print(_json.dumps(payload))
        return
    elif parsed.prepare_checkin:
        import json as _json
        from datetime import datetime, timezone
        result = build_checkin_context(config)
        if result.error:
            logger.error(f"Prepare checkin failed: {result.error}")
            sys.exit(1)
        payload = {
            "type": "checkin-prepared",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "recentReflections": result.recentReflections,
            "recentIdeas": result.recentIdeas,
            "userProfile": result.userProfile,
            "channels": result.channels,
        }
        print(_json.dumps(payload))
        return
    elif parsed.prepare_learn:
        import json as _json
        from datetime import datetime, timezone
        result = build_learn_context(config)
        if result.error:
            logger.error(f"Prepare learn failed: {result.error}")
            sys.exit(1)
        payload = {
            "type": "learn-prepared",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "knownAnswers": result.knownAnswers,
            "previouslyAsked": result.previouslyAsked,
            "channels": result.channels,
        }
        print(_json.dumps(payload))
        return
    elif parsed.github:
        result = run_github_scan(config)
        logger.info(f"GitHub scan: repos={result.repos_found}, stored={result.summaries_stored}")
    elif parsed.prepare_meta_reflect:
        import json as _json
        from datetime import datetime, timezone
        from dataclasses import asdict
        result = build_meta_reflection_context(config)
        if result.error:
            logger.error(f"Prepare meta-reflect failed: {result.error}")
            sys.exit(1)
        payload = {
            "type": "meta-reflect-prepared",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "recentReflections": result.recentReflections,
            "recentMetaReflections": result.recentMetaReflections,
            "devLog": result.devLog,
            "userFeedback": result.userFeedback,
            "feedbackAnalysis": result.feedbackAnalysis,
            "feedSources": result.feedSources,
            "userContext": result.userContext,
            "previousProposals": result.previousProposals,
            "proceduralDefaults": result.proceduralDefaults,
            "channels": result.channels,
        }
        print(_json.dumps(payload))
        return
    elif parsed.prepare_audit:
        import json as _json
        from datetime import datetime, timezone
        known_sources = [f.get("name", "") for f in feeds if f.get("name")]
        result = build_audit_context(config, known_sources=known_sources)
        if result.error:
            logger.error(f"Prepare audit failed: {result.error}")
            sys.exit(1)
        payload = {
            "type": "self-audit-prepared",
            "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "devLogEntries": result.devLogEntries,
            "recentMetaReflections": result.recentMetaReflections,
            "recentDeepReflections": result.recentDeepReflections,
            "userFeedback": result.userFeedback,
            "feedEngagementSummary": result.feedEngagementSummary,
            "zeroEngagementFeeds": result.zeroEngagementFeeds,
            "channels": result.channels,
        }
        print(_json.dumps(payload))
        return
    elif parsed.prepare_metime:
        import json as _json
        result = build_metime_context(config, feeds=feeds)
        if result.error:
            logger.error(f"Prepare me-time failed: {result.error}")
            sys.exit(1)
        payload = {
            "type": "metime-prepared",
            "date": result.date,
            "articles": result.articles,
            "article_count": result.article_count,
        }
        print(_json.dumps(payload))
        return
    elif parsed.feedback_analysis:
        known_sources = [f.get("name", "") for f in feeds if f.get("name")]
        result = run_feedback_analysis(config, known_sources=known_sources)
        logger.info(
            f"Feedback analysis: total={result.total_feedback}, "
            f"drift_signals={len(result.drift_signals)}, "
            f"zero_engagement={len(result.zero_engagement_sources)}, "
            f"stored={result.stored}, error={result.error}"
        )
        emit_pipeline_event("feedback-analysis", success=result.error is None, payload={
            "content": f"Feedback analysis completed — {result.total_feedback} signals, {len(result.drift_signals)} drift signals",
            "total_feedback": result.total_feedback,
            "drift_signals": len(result.drift_signals),
            "zero_engagement_sources": result.zero_engagement_sources,
        })
    elif parsed.idea_tickets:
        result = run_idea_ticket_generation(config)
        logger.info(
            f"Idea tickets: drafted={result.drafted}, skipped={result.skipped}, "
            f"failed={result.failed}, error={result.error}"
        )
        emit_pipeline_event("idea-tickets", success=result.error is None, payload={
            "content": f"Idea ticket drafts generated — {result.drafted} drafted, {result.skipped} skipped, {result.failed} failed",
            "drafted": result.drafted,
            "skipped": result.skipped,
            "failed": result.failed,
        })


if __name__ == "__main__":
    main()
