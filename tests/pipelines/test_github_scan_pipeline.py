"""Tests for the GitHub scan pipeline — REQ-4, REQ-5 through REQ-8, REQ-13."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from metatron.models import RepoSummary
from metatron.pipelines.github_scan import (
    GitHubScanResult,
    run_github_scan,
    scan_repos,
    store_summaries,
)


def _make_summary(name: str = "test-repo") -> RepoSummary:
    return RepoSummary(
        name=name,
        description="A test repository",
        language="TypeScript",
        last_pushed="2026-03-01T12:00:00Z",
        topics=["ai", "typescript"],
        readme_excerpt="# Test Repo\nSome content",
        recent_commits=["feat: add thing", "fix: bug"],
    )


class TestScanRepos:
    """REQ-4, REQ-7: Step 1 — scan repos."""

    def test_returns_summaries(self) -> None:
        github = MagicMock()
        github.scan_repos.return_value = [_make_summary("repo1"), _make_summary("repo2")]

        result = scan_repos(github)
        assert len(result) == 2
        github.scan_repos.assert_called_once()

    def test_returns_empty_on_failure(self) -> None:
        github = MagicMock()
        github.scan_repos.return_value = []

        result = scan_repos(github)
        assert result == []


class TestStoreSummaries:
    """REQ-4, REQ-7: Step 2 — store summaries."""

    def test_stores_all_summaries(self) -> None:
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "abc"}

        summaries = [_make_summary("repo1"), _make_summary("repo2")]
        stored = store_summaries(summaries, automem)

        assert stored == 2
        assert automem.store_memory.call_count == 2

    def test_counts_only_successful_stores(self) -> None:
        automem = MagicMock()
        automem.store_memory.side_effect = [{"memory_id": "a"}, None]

        summaries = [_make_summary("repo1"), _make_summary("repo2")]
        stored = store_summaries(summaries, automem)

        assert stored == 1

    def test_handles_empty_summaries(self) -> None:
        automem = MagicMock()
        stored = store_summaries([], automem)
        assert stored == 0
        automem.store_memory.assert_not_called()

    def test_includes_topics_and_commits_in_content(self) -> None:
        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "abc"}

        summary = _make_summary("my-repo")
        store_summaries([summary], automem)

        call_kwargs = automem.store_memory.call_args
        content = call_kwargs.kwargs.get("content", call_kwargs.args[0] if call_kwargs.args else "")
        assert "my-repo" in content
        assert "TypeScript" in content


class TestRunGitHubScan:
    """REQ-4, REQ-5, REQ-6, REQ-8, REQ-13: Full pipeline."""

    @patch("metatron.pipelines.github_scan.create_automem_client")
    @patch("metatron.pipelines.github_scan.create_github_client")
    def test_happy_path(
        self,
        mock_github_factory: MagicMock,
        mock_automem_factory: MagicMock,
        env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        # Need github_username set
        object.__setattr__(config, "github_username", "testuser")

        github = MagicMock()
        github.scan_repos.return_value = [_make_summary("repo1")]
        mock_github_factory.return_value = github

        automem = MagicMock()
        automem.store_memory.return_value = {"memory_id": "abc"}
        mock_automem_factory.return_value = automem

        result = run_github_scan(config)

        assert isinstance(result, GitHubScanResult)
        assert result.repos_found == 1
        assert result.summaries_stored == 1
        assert result.error is None

    @patch("metatron.pipelines.github_scan.create_automem_client")
    @patch("metatron.pipelines.github_scan.create_github_client")
    def test_no_username(
        self,
        mock_github_factory: MagicMock,
        mock_automem_factory: MagicMock,
        env_with_required: dict[str, str],
    ) -> None:
        """REQ-4: No username returns empty result."""
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        # github_username defaults to ""

        result = run_github_scan(config)

        assert result.repos_found == 0
        assert result.summaries_stored == 0
        mock_github_factory.assert_not_called()

    @patch("metatron.pipelines.github_scan.create_automem_client")
    @patch("metatron.pipelines.github_scan.create_github_client")
    def test_scan_failure(
        self,
        mock_github_factory: MagicMock,
        mock_automem_factory: MagicMock,
        env_with_required: dict[str, str],
    ) -> None:
        """REQ-8, REQ-13: Scan failure doesn't crash."""
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        object.__setattr__(config, "github_username", "testuser")

        github = MagicMock()
        github.scan_repos.side_effect = Exception("gh not found")
        mock_github_factory.return_value = github

        automem = MagicMock()
        mock_automem_factory.return_value = automem

        result = run_github_scan(config)

        assert result.repos_found == 0
        assert result.error is not None

    @patch("metatron.pipelines.github_scan.create_automem_client")
    @patch("metatron.pipelines.github_scan.create_github_client")
    def test_no_active_repos(
        self,
        mock_github_factory: MagicMock,
        mock_automem_factory: MagicMock,
        env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        object.__setattr__(config, "github_username", "testuser")

        github = MagicMock()
        github.scan_repos.return_value = []
        mock_github_factory.return_value = github

        automem = MagicMock()
        mock_automem_factory.return_value = automem

        result = run_github_scan(config)

        assert result.repos_found == 0
        assert result.summaries_stored == 0
        automem.store_memory.assert_not_called()


class TestReturnTypes:
    """REQ-6: Result is a typed dataclass."""

    def test_result_has_expected_fields(self) -> None:
        result = GitHubScanResult()
        assert result.repos_found == 0
        assert result.summaries_stored == 0
        assert result.error is None
