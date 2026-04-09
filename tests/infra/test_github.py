"""Tests for GitHubClient — REQ-13 through REQ-15, REQ-18, REQ-19, REQ-20."""

from __future__ import annotations

import base64
import json
import subprocess
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from metatron.infra.github import GitHubClient, create_github_client
from metatron.models import RepoSummary


@pytest.fixture()
def client() -> GitHubClient:
    """A default GitHubClient for testing."""
    return GitHubClient(username="testuser", active_days=30)


def _make_completed_process(
    stdout: str = "",
    stderr: str = "",
    returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["gh"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class TestConstructor:
    """REQ-14: GitHubClient accepts username and active_days."""

    def test_stores_username(self, client: GitHubClient) -> None:
        assert client.username == "testuser"

    def test_stores_active_days(self, client: GitHubClient) -> None:
        assert client.active_days == 30


class TestRunGh:
    """Internal _run_gh method handles subprocess edge cases."""

    @patch("metatron.infra.github.subprocess.run")
    def test_returns_stdout_on_success(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="  output  ")
        result = client._run_gh(["repo", "list"])
        assert result == "output"

    @patch("metatron.infra.github.subprocess.run")
    def test_returns_empty_on_nonzero_exit(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(returncode=1, stderr="error")
        result = client._run_gh(["repo", "list"])
        assert result == ""

    @patch("metatron.infra.github.subprocess.run")
    def test_returns_empty_on_timeout(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd=["gh"], timeout=30)
        result = client._run_gh(["repo", "list"])
        assert result == ""

    @patch("metatron.infra.github.subprocess.run")
    def test_returns_empty_on_missing_cli(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.side_effect = FileNotFoundError("gh not found")
        result = client._run_gh(["repo", "list"])
        assert result == ""


class TestListRepos:
    """REQ-13, REQ-14: list_repos via gh CLI."""

    @patch("metatron.infra.github.subprocess.run")
    def test_list_repos_succeeds(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        repos = [{"name": "project-a"}, {"name": "project-b"}]
        mock_run.return_value = _make_completed_process(stdout=json.dumps(repos))

        result = client.list_repos()

        assert result == repos
        cmd = mock_run.call_args.args[0]
        assert "testuser" in cmd
        assert "--limit" in cmd

    @patch("metatron.infra.github.subprocess.run")
    def test_list_repos_empty_output(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="")
        result = client.list_repos()
        assert result == []

    @patch("metatron.infra.github.subprocess.run")
    def test_list_repos_invalid_json(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="not json")
        result = client.list_repos()
        assert result == []

    @patch("metatron.infra.github.subprocess.run")
    def test_list_repos_cli_failure(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(returncode=1, stderr="fail")
        result = client.list_repos()
        assert result == []


class TestFilterActiveRepos:
    """REQ-15: filter_active_repos by push date."""

    def test_filters_by_date(self, client: GitHubClient) -> None:
        now = datetime.now(timezone.utc)
        recent = (now - timedelta(days=5)).isoformat()
        old = (now - timedelta(days=60)).isoformat()

        repos = [
            {"name": "recent", "pushedAt": recent},
            {"name": "old", "pushedAt": old},
        ]
        result = client.filter_active_repos(repos)
        assert len(result) == 1
        assert result[0]["name"] == "recent"

    def test_uses_custom_days(self, client: GitHubClient) -> None:
        now = datetime.now(timezone.utc)
        pushed = (now - timedelta(days=10)).isoformat()
        repos = [{"name": "r", "pushedAt": pushed}]

        result = client.filter_active_repos(repos, days=5)
        assert result == []

        result = client.filter_active_repos(repos, days=15)
        assert len(result) == 1

    def test_skips_missing_pushed_at(self, client: GitHubClient) -> None:
        repos = [{"name": "r", "pushedAt": ""}]
        result = client.filter_active_repos(repos)
        assert result == []

    def test_handles_z_suffix(self, client: GitHubClient) -> None:
        now = datetime.now(timezone.utc)
        recent = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        repos = [{"name": "r", "pushedAt": recent}]
        result = client.filter_active_repos(repos)
        assert len(result) == 1


class TestFetchReadme:
    """REQ-15: fetch_readme decodes base64."""

    @patch("metatron.infra.github.subprocess.run")
    def test_decodes_base64(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        content = base64.b64encode(b"# My Project\nThis is a readme").decode()
        mock_run.return_value = _make_completed_process(stdout=content)

        result = client.fetch_readme("my-project")
        assert "My Project" in result
        assert "This is a readme" in result

    @patch("metatron.infra.github.subprocess.run")
    def test_truncates_to_500_chars(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        content = base64.b64encode(("A" * 600).encode()).decode()
        mock_run.return_value = _make_completed_process(stdout=content)

        result = client.fetch_readme("project")
        assert len(result) == 500

    @patch("metatron.infra.github.subprocess.run")
    def test_empty_on_failure(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="")
        result = client.fetch_readme("project")
        assert result == ""

    @patch("metatron.infra.github.subprocess.run")
    def test_uses_correct_api_path(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="")
        client.fetch_readme("my-repo")
        cmd = mock_run.call_args.args[0]
        assert "repos/testuser/my-repo/readme" in " ".join(cmd)


class TestFetchRecentCommits:
    """REQ-15: fetch_recent_commits parses messages."""

    @patch("metatron.infra.github.subprocess.run")
    def test_parses_commit_messages(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(
            stdout="Fix bug\nAdd feature\nUpdate docs"
        )

        result = client.fetch_recent_commits("project", count=5)
        assert result == ["Fix bug", "Add feature", "Update docs"]

    @patch("metatron.infra.github.subprocess.run")
    def test_limits_to_count(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(
            stdout="A\nB\nC\nD\nE\nF"
        )

        result = client.fetch_recent_commits("project", count=3)
        assert len(result) == 3

    @patch("metatron.infra.github.subprocess.run")
    def test_empty_on_failure(
        self, mock_run: MagicMock, client: GitHubClient
    ) -> None:
        mock_run.return_value = _make_completed_process(stdout="")
        result = client.fetch_recent_commits("project")
        assert result == []


class TestScanRepos:
    """REQ-15: scan_repos orchestrates full scan."""

    @patch.object(GitHubClient, "fetch_recent_commits", return_value=["commit 1"])
    @patch.object(GitHubClient, "fetch_readme", return_value="readme text")
    @patch.object(GitHubClient, "filter_active_repos")
    @patch.object(GitHubClient, "list_repos")
    def test_scan_repos_orchestrates(
        self,
        mock_list: MagicMock,
        mock_filter: MagicMock,
        mock_readme: MagicMock,
        mock_commits: MagicMock,
        client: GitHubClient,
    ) -> None:
        mock_list.return_value = [
            {
                "name": "project-a",
                "description": "A project",
                "primaryLanguage": {"name": "Python"},
                "pushedAt": "2026-03-01T00:00:00Z",
                "repositoryTopics": [{"name": "ai"}],
            }
        ]
        mock_filter.return_value = mock_list.return_value

        summaries = client.scan_repos()

        assert len(summaries) == 1
        s = summaries[0]
        assert isinstance(s, RepoSummary)
        assert s.name == "project-a"
        assert s.description == "A project"
        assert s.language == "Python"
        assert s.topics == ["ai"]
        assert s.readme_excerpt == "readme text"
        assert s.recent_commits == ["commit 1"]

    @patch.object(GitHubClient, "fetch_recent_commits", return_value=[])
    @patch.object(GitHubClient, "fetch_readme", return_value="")
    @patch.object(GitHubClient, "filter_active_repos")
    @patch.object(GitHubClient, "list_repos")
    def test_handles_null_language(
        self,
        mock_list: MagicMock,
        mock_filter: MagicMock,
        mock_readme: MagicMock,
        mock_commits: MagicMock,
        client: GitHubClient,
    ) -> None:
        mock_list.return_value = [
            {
                "name": "p",
                "description": None,
                "primaryLanguage": None,
                "pushedAt": "",
                "repositoryTopics": None,
            }
        ]
        mock_filter.return_value = mock_list.return_value

        summaries = client.scan_repos()
        assert summaries[0].language == "unknown"
        assert summaries[0].description == ""
        assert summaries[0].topics == []


class TestBuildProjectContext:
    """REQ-15: build_project_context formats summaries."""

    def test_formats_summaries(self) -> None:
        summaries = [
            RepoSummary(
                name="project-a",
                description="A project",
                language="Python",
                last_pushed="2026-03-01",
                topics=["ai", "ml"],
                recent_commits=["Fix bug", "Add feature", "Update docs", "Extra"],
            )
        ]
        result = GitHubClient.build_project_context(summaries)
        assert "project-a" in result
        assert "Python" in result
        assert "A project" in result
        assert "ai, ml" in result
        assert "Fix bug" in result
        assert "Extra" not in result  # Only first 3 commits

    def test_empty_summaries(self) -> None:
        result = GitHubClient.build_project_context([])
        assert result == ""

    def test_no_topics_or_commits(self) -> None:
        summaries = [
            RepoSummary(
                name="minimal", description="", language="Go", last_pushed=""
            )
        ]
        result = GitHubClient.build_project_context(summaries)
        assert "minimal" in result
        assert "Topics" not in result
        assert "Recent work" not in result


class TestRepoSummaryModel:
    """REQ-18: RepoSummary defined in models.py."""

    def test_import_from_models(self) -> None:
        from metatron.models import RepoSummary  # noqa: F401

    def test_dataclass_fields(self) -> None:
        s = RepoSummary(
            name="test",
            description="desc",
            language="Python",
            last_pushed="2026-03-01",
        )
        assert s.name == "test"
        assert s.topics == []
        assert s.readme_excerpt == ""
        assert s.recent_commits == []

    def test_all_fields_set(self) -> None:
        s = RepoSummary(
            name="test",
            description="desc",
            language="Python",
            last_pushed="2026-03-01",
            topics=["ai"],
            readme_excerpt="readme",
            recent_commits=["c1"],
        )
        assert s.topics == ["ai"]
        assert s.readme_excerpt == "readme"
        assert s.recent_commits == ["c1"]


class TestCreateGithubClient:
    """REQ-19: Factory function creates client from config."""

    def test_creates_from_config(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from metatron.config import MetatronConfig

        monkeypatch.setenv("GITHUB_USERNAME", "octocat")
        monkeypatch.setenv("GITHUB_ACTIVE_DAYS", "14")
        config = MetatronConfig.from_env()
        client = create_github_client(config)
        assert client.username == "octocat"
        assert client.active_days == 14

    def test_defaults_when_not_set(
        self,
        clean_env: None,
        env_with_required: dict[str, str],
    ) -> None:
        from metatron.config import MetatronConfig

        config = MetatronConfig.from_env()
        client = create_github_client(config)
        assert client.username == ""
        assert client.active_days == 30


class TestReExports:
    """REQ-20: Classes re-exported from metatron.infra and metatron."""

    def test_import_from_infra(self) -> None:
        from metatron.infra import GitHubClient, create_github_client  # noqa: F401

    def test_import_from_metatron(self) -> None:
        from metatron import GitHubClient, create_github_client  # noqa: F401
