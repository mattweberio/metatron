"""Integration tests: channel routing across Metatron pipelines.

Verifies REQ-1 through REQ-8 from the SLACK-32 spec — each pipeline routes
Slack posts to the correct channel based on SlackChannelConfig, with proper
fallback when per-content channels are unset.

Note: Learn channel routing is now handled by the TypeScript executor.
Tests for learn routing have been removed from this file.
"""

from __future__ import annotations
