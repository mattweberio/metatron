"""End-to-end Metatron pipeline tests.

Each test runs a real pipeline with dry_run=True (skips Slack posting
but still calls Claude and AutoMem). These verify the full flow works
end-to-end: context recall → Claude invocation → output parsing → storage.

These are SLOW (each pipeline calls Claude Opus) and EXPENSIVE (tokens).
Run separately from the unit test suite:
    python -m pytest tests/e2e/test_pipelines_e2e.py -x -v

Requires: AutoMem on localhost:8001, Claude CLI available
"""

import os
import logging

import pytest
import requests

logger = logging.getLogger(__name__)

AUTOMEM_URL = os.environ.get("AUTOMEM_URL", "http://localhost:8001")
AUTOMEM_TOKEN = os.environ.get(
    "AUTOMEM_API_TOKEN",
    os.environ.get("AUTOMEM_TOKEN", "automem-local-token-455755308a50e4144afd00150be35cd4"),
)


def _check_automem() -> bool:
    try:
        return requests.get(
            f"{AUTOMEM_URL}/health",
            headers={"Authorization": f"Bearer {AUTOMEM_TOKEN}"},
            timeout=5,
        ).ok
    except Exception:
        return False


def _check_claude() -> bool:
    """Check if claude CLI is available."""
    import subprocess
    try:
        result = subprocess.run(
            ["claude", "--version"],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _check_automem() or not _check_claude(),
    reason="AutoMem or Claude CLI not available",
)


def _make_config():
    """Build a MetatronConfig for testing.

    Loads .env from the metatron package root to ensure env vars are set.
    """
    from pathlib import Path
    from dotenv import load_dotenv
    from metatron.config import MetatronConfig

    # Ensure .env is loaded even when pytest is run from a different cwd
    metatron_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(metatron_root / ".env")

    return MetatronConfig.from_env()


class TestLearnPipeline:
    """Learn: gather context for a learning question."""

    def test_learn_prepares_context(self):
        """build_learn_context should return structured context."""
        from metatron.pipelines.learn import LearnPrepareResult, build_learn_context

        config = _make_config()
        result = build_learn_context(config)

        assert isinstance(result, LearnPrepareResult), f"Wrong type: {type(result)}"
        assert result.error is None, f"Learn prepare failed: {result.error}"
        assert isinstance(result.previouslyAsked, list)
        assert isinstance(result.knownAnswers, list)
        assert isinstance(result.channels, dict)
        logger.info(
            f"Learn: {len(result.previouslyAsked)} asked, "
            f"{len(result.knownAnswers)} known answers"
        )


class TestCheckinPipeline:
    """Checkin: gather personal context for Cortex."""

    def test_checkin_prepares_context(self):
        """Checkin pipeline should gather context without errors."""
        from metatron.pipelines.checkin import build_checkin_context

        config = _make_config()
        result = build_checkin_context(config)

        assert result.error is None, f"Checkin prepare failed: {result.error}"
        # Context may be empty if AutoMem has no data, but should not error
        assert isinstance(result.recentReflections, list)
        assert isinstance(result.recentIdeas, list)
        assert isinstance(result.userProfile, list)


class TestMetaReflectPipeline:
    """Meta-reflect: context preparation for Cortex self-assessment."""

    def test_meta_reflect_prepares_context(self):
        """build_meta_reflection_context should return structured context."""
        from metatron.pipelines.meta_reflect import MetaReflectPrepareResult, build_meta_reflection_context

        config = _make_config()
        result = build_meta_reflection_context(config)

        assert isinstance(result, MetaReflectPrepareResult), f"Wrong type: {type(result)}"
        assert result.error is None, f"Meta-reflect prepare failed: {result.error}"
        assert isinstance(result.recentReflections, list)
        assert isinstance(result.recentMetaReflections, list)
        assert isinstance(result.devLog, list)
        assert isinstance(result.userFeedback, list)
        assert isinstance(result.feedSources, list)
        assert isinstance(result.userContext, list)
        assert isinstance(result.previousProposals, list)
        assert isinstance(result.proceduralDefaults, list)
        assert isinstance(result.channels, dict)
        logger.info(
            f"Meta-reflect: {len(result.recentReflections)} reflections, "
            f"{len(result.recentMetaReflections)} meta-reflections, "
            f"{len(result.devLog)} dev log, {len(result.userFeedback)} feedback"
        )


class TestSelfAuditPipeline:
    """Self-audit: weekly context preparation."""

    def test_self_audit_prepares_context(self):
        """build_audit_context should return structured context."""
        from metatron.pipelines.self_audit import SelfAuditPrepareResult, build_audit_context

        config = _make_config()
        result = build_audit_context(config)

        assert isinstance(result, SelfAuditPrepareResult), f"Wrong type: {type(result)}"
        assert result.error is None, f"Self-audit prepare failed: {result.error}"
        assert isinstance(result.devLogEntries, list)
        assert isinstance(result.recentMetaReflections, list)
        assert isinstance(result.recentDeepReflections, list)
        assert isinstance(result.userFeedback, list)
        assert isinstance(result.channels, dict)
        logger.info(
            f"Self-audit: {len(result.devLogEntries)} dev log, "
            f"{len(result.recentMetaReflections)} meta-reflections, "
            f"{len(result.recentDeepReflections)} reflections, "
            f"{len(result.userFeedback)} feedback"
        )


class TestEventEmission:
    """Verify pipelines emit events to the orchestrator."""

    def test_orchestrator_accepts_pipeline_event(self):
        """POST /events should accept a pipeline-complete event."""
        orch_url = os.environ.get("ORCHESTRATOR_URL", "http://localhost:3200")
        orch_token = os.environ.get(
            "ORCHESTRATOR_TOKEN", "homura-orch-token-a1b2c3d4e5f6"
        )

        resp = requests.post(
            f"{orch_url}/events",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {orch_token}",
            },
            json={
                "type": "pipeline-complete",
                "source": "metatron:e2e-test",
                "traceId": f"e2e-{os.getpid()}",
                "depth": 0,
                "payload": {"test": True},
            },
            timeout=10,
        )

        assert resp.status_code in (200, 202), f"Event rejected: {resp.status_code} {resp.text}"
        data = resp.json()
        assert data.get("accepted") is True or data.get("status") == "accepted", (
            f"Event not accepted: {data}"
        )
