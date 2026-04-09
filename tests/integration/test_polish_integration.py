"""Integration tests for POLISH-01/02/03 — verify refactors work together.

Covers:
- REQ-2: extract_memory_contents / recall_with_legacy_tags usage across pipelines
- REQ-3: store_memory calls use metatron: tags only
- REQ-4: recall paths query both metatron: and sentinel: namespaces
- REQ-5: no duplicate inline fence-stripping in pipelines
- REQ-6: no duplicate inline recall-extract in pipelines
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from metatron.domain.context import (
    build_reflection_history,
    extract_memory_contents,
    recall_with_legacy_tags,
)
from metatron.pipelines.checkin import build_checkin_context
from metatron.pipelines.digest import (
    build_curation_context,
)
from metatron.pipelines.learn import (
    build_learn_context,
)

SRC_DIR = Path(__file__).resolve().parent.parent.parent / "src" / "metatron"
PIPELINES_DIR = SRC_DIR / "pipelines"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_recall_response(contents: list[str]) -> dict:
    """Build a mock recall_memories return value."""
    return {
        "memories": [{"content": c} for c in contents],
        "total": len(contents),
    }


def _make_recall_side_effect(*batches: list[str]):
    """Build a side_effect list for sequential recall_memories calls.

    Each batch becomes a recall response.  Order matters — calls consume
    batches left-to-right.
    """
    return [_make_recall_response(b) for b in batches]


def _collect_pipeline_files() -> list[Path]:
    """Collect all .py files under src/metatron/pipelines/."""
    return sorted(PIPELINES_DIR.rglob("*.py"))


# ---------------------------------------------------------------------------
# REQ-2: All pipelines use centralized memory recall helpers
# ---------------------------------------------------------------------------


class TestExtractMemoryContentsIntegration:
    """REQ-2: All pipelines use extract_memory_contents / recall_with_legacy_tags."""

    def test_digest_context_uses_recall_with_legacy_tags(self) -> None:
        """build_curation_context() calls recall_with_legacy_tags for personality data."""
        automem = MagicMock()
        # recall_with_legacy_tags calls extract_memory_contents which calls recall_memories
        # For each recall_with_legacy_tags call: 2 recall_memories calls (new tag, then legacy)
        # build_curation_context has 3 recall_with_legacy_tags + 2 direct recalls for feedback
        automem.recall_memories.side_effect = _make_recall_side_effect(
            ["Deep thought about AI"],          # metatron:reflection
            ["Legacy reflection"],              # sentinel:reflection
            ["User likes Rust"],                # metatron:learn:answer
            [],                                 # sentinel:learn:answer
            ["Project homurai"],                # metatron:github
            [],                                 # sentinel:github
            {"memories": [], "total": 0},       # metatron:feedback (direct call)
            {"memories": [], "total": 0},       # sentinel:feedback (direct call)
        )
        # Fix: the direct calls return dicts, not lists
        automem.recall_memories.side_effect = [
            _make_recall_response(["Deep thought about AI"]),
            _make_recall_response(["Legacy reflection"]),
            _make_recall_response(["User likes Rust"]),
            _make_recall_response([]),
            _make_recall_response(["Project homurai"]),
            _make_recall_response([]),
            _make_recall_response([]),  # feedback new (metatron:feedback)
            _make_recall_response([]),  # feedback legacy (sentinel:feedback)
            _make_recall_response([]),  # feedback item (sentinel:item:feedback)
            _make_recall_response(["Previous idea: MCP headers"]),  # metatron:idea
            _make_recall_response([]),  # sentinel:idea (legacy)
        ]

        context, feedback, previous_ideas = build_curation_context(automem)

        assert "Deep thought about AI" in context
        assert "User likes Rust" in context
        assert "Project homurai" in context
        assert "Previous idea: MCP headers" in previous_ideas
        # At least 11 recall calls: 6 from recall_with_legacy_tags + 3 direct feedback + 2 ideas
        assert automem.recall_memories.call_count >= 11

    @patch("metatron.pipelines.learn.create_automem_client")
    def test_learn_context_uses_recall_with_legacy_tags(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        """build_learn_context() queries both tag namespaces via helpers."""
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["What is your favorite color?"]),  # metatron:learn:asked
            _make_recall_response(["Old question"]),                  # sentinel:learn:asked
            _make_recall_response(["Likes Python"]),                  # metatron:learn:answer
            _make_recall_response([]),                                # sentinel:learn:answer
        ]
        mock_automem_factory.return_value = automem

        result = build_learn_context(config)

        assert "What is your favorite color?" in result.previouslyAsked
        assert "Old question" in result.previouslyAsked
        assert "Likes Python" in result.knownAnswers
        # 4 calls: 2 per recall_with_legacy_tags * 2 tag pairs
        assert automem.recall_memories.call_count == 4

    @patch("metatron.pipelines.checkin.create_automem_client")
    def test_checkin_context_uses_recall_with_legacy_tags(
        self, mock_automem_factory: MagicMock, env_with_required: dict[str, str],
    ) -> None:
        """build_checkin_context() queries both namespaces for reflections/ideas/profile."""
        from metatron.config import MetatronConfig
        config = MetatronConfig.from_env()

        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["Today was productive"]),   # metatron:reflection
            _make_recall_response([]),                         # sentinel:reflection
            _make_recall_response(["Build a CLI tool"]),       # metatron:idea
            _make_recall_response([]),                         # sentinel:idea
            _make_recall_response(["Prefers TypeScript"]),     # metatron:learn:answer
            _make_recall_response([]),                         # sentinel:learn:answer
        ]
        mock_automem_factory.return_value = automem

        result = build_checkin_context(config)

        assert "Today was productive" in result.recentReflections
        assert "Build a CLI tool" in result.recentIdeas
        assert "Prefers TypeScript" in result.userProfile
        # 6 calls: 2 per recall_with_legacy_tags * 3 tag pairs
        assert automem.recall_memories.call_count == 6

    def test_build_reflection_history_uses_extract_memory_contents(self) -> None:
        """build_reflection_history queries metatron:reflection:deep + sentinel:reflection."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["Deep insight one", "Deep insight two"]),  # metatron:reflection:deep
            _make_recall_response(["Legacy reflection three"]),               # sentinel:reflection
        ]

        reflections = build_reflection_history(automem, limit=5)

        assert "Deep insight one" in reflections
        assert "Deep insight two" in reflections
        assert "Legacy reflection three" in reflections
        assert automem.recall_memories.call_count == 2


# ---------------------------------------------------------------------------
# REQ-3 & REQ-4: Tag namespace migration
# ---------------------------------------------------------------------------


class TestTagNamespaceIntegration:
    """REQ-3: Writes use metatron: tags. REQ-4: Reads query both namespaces."""

    def test_recall_queries_both_namespaces(self) -> None:
        """recall_with_legacy_tags() queries metatron: first, then sentinel:."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["new content"]),
            _make_recall_response(["legacy content"]),
        ]

        results = recall_with_legacy_tags(
            automem, "test query",
            new_tag="metatron:test", legacy_tag="sentinel:test", limit=10,
        )

        assert "new content" in results
        assert "legacy content" in results

        # Verify call order: metatron: first, sentinel: second
        calls = automem.recall_memories.call_args_list
        assert len(calls) == 2
        assert calls[0].kwargs["tags"] == ["metatron:test"]
        assert calls[1].kwargs["tags"] == ["sentinel:test"]

    def test_recall_deduplicates_across_namespaces(self) -> None:
        """Duplicate content from both namespaces is deduplicated."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["shared content", "new only"]),
            _make_recall_response(["shared content", "legacy only"]),
        ]

        results = recall_with_legacy_tags(
            automem, "test query",
            new_tag="metatron:test", legacy_tag="sentinel:test", limit=10,
        )

        # "shared content" appears only once
        assert results.count("shared content") == 1
        assert "new only" in results
        assert "legacy only" in results

    def test_recall_skips_legacy_when_limit_met(self) -> None:
        """If primary results meet the limit, legacy query is skipped."""
        automem = MagicMock()
        automem.recall_memories.side_effect = [
            _make_recall_response(["a", "b", "c"]),  # 3 results, limit=3
        ]

        results = recall_with_legacy_tags(
            automem, "test query",
            new_tag="metatron:test", legacy_tag="sentinel:test", limit=3,
        )

        assert len(results) == 3
        # Only one call made — legacy skipped
        assert automem.recall_memories.call_count == 1


# ---------------------------------------------------------------------------
# REQ-5 & REQ-6: Code scan — no leftover duplicate patterns
# ---------------------------------------------------------------------------


def _find_recall_memories_calls(tree: ast.AST) -> list[tuple[int, str]]:
    """Find all `.recall_memories(...)` method calls in an AST.

    Returns list of (line_number, receiver_name) tuples.
    Only matches attribute-style calls: `something.recall_memories(...)`.
    """
    calls: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "recall_memories":
            receiver = ""
            if isinstance(func.value, ast.Name):
                receiver = func.value.id
            calls.append((node.lineno, receiver))
    return calls


def _find_strip_markdown_fences_calls(tree: ast.AST) -> list[int]:
    """Find all `strip_markdown_fences(...)` calls in an AST.

    Returns list of line numbers.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "strip_markdown_fences":
            lines.append(node.lineno)
        elif isinstance(func, ast.Attribute) and func.attr == "strip_markdown_fences":
            lines.append(node.lineno)
    return lines


def _get_enclosing_function(tree: ast.AST, target_lineno: int) -> str | None:
    """Find the function name that encloses a given line number."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Check if target line falls within this function's range
            if hasattr(node, "end_lineno") and node.end_lineno is not None:
                if node.lineno <= target_lineno <= node.end_lineno:
                    return node.name
    return None


class TestNoDuplicatePatterns:
    """REQ-5, REQ-6: Code scan — no leftover duplicate patterns."""

    def test_no_inline_fence_stripping_in_pipelines(self) -> None:
        """REQ-5: Only _parse_curation_response in digest.py calls strip_markdown_fences.

        No other pipeline file should call strip_markdown_fences directly.
        """
        violations: list[str] = []

        for py_file in _collect_pipeline_files():
            if py_file.name == "__init__.py":
                continue
            source = py_file.read_text()
            if "strip_markdown_fences" not in source:
                continue

            tree = ast.parse(source)
            call_lines = _find_strip_markdown_fences_calls(tree)

            for lineno in call_lines:
                enclosing = _get_enclosing_function(tree, lineno)
                rel = py_file.relative_to(PIPELINES_DIR)
                violations.append(f"{rel}:{lineno} in {enclosing or '<module>'}")

        if violations:
            pytest.fail(
                "Found inline strip_markdown_fences() calls in pipelines "
                "(should use invoke_json instead):\n"
                + "\n".join(f"  {v}" for v in violations)
            )

    def test_no_inline_recall_extract_in_pipelines(self) -> None:
        """REQ-6: No direct automem.recall_memories() in pipelines except allowed sites.

        Allowed exceptions:
        - build_curation_context() in digest.py (needs raw metadata for feedback)
        """
        violations: list[str] = []

        for py_file in _collect_pipeline_files():
            if py_file.name == "__init__.py":
                continue
            source = py_file.read_text()
            if "recall_memories" not in source:
                continue

            tree = ast.parse(source)
            calls = _find_recall_memories_calls(tree)

            for lineno, receiver in calls:
                enclosing = _get_enclosing_function(tree, lineno)
                # Allowed: build_curation_context in digest.py (feedback recall)
                if py_file.name == "digest.py" and enclosing == "build_curation_context":
                    continue
                rel = py_file.relative_to(PIPELINES_DIR)
                violations.append(
                    f"{rel}:{lineno} {receiver}.recall_memories() in {enclosing or '<module>'}"
                )

        if violations:
            pytest.fail(
                "Found inline recall_memories() calls in pipelines "
                "(should use extract_memory_contents or recall_with_legacy_tags):\n"
                + "\n".join(f"  {v}" for v in violations)
            )

    def test_allowed_exceptions_documented(self) -> None:
        """Verify that the known exceptions actually exist where expected.

        If these don't exist, the scan tests above have false passes.
        """
        # digest.py build_curation_context should have direct recall_memories for feedback
        digest_src = (PIPELINES_DIR / "digest.py").read_text()
        tree = ast.parse(digest_src)
        feedback_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "recall_memories":
                enclosing = _get_enclosing_function(tree, node.lineno)
                if enclosing == "build_curation_context":
                    feedback_calls.append(node.lineno)

        assert len(feedback_calls) >= 2, (
            f"Expected at least 2 direct recall_memories calls in build_curation_context "
            f"(feedback new + legacy), found {len(feedback_calls)}"
        )

    def test_pipeline_files_exist(self) -> None:
        """Sanity check: we're scanning real pipeline files."""
        files = _collect_pipeline_files()
        names = {f.name for f in files}
        assert "digest.py" in names
        assert "learn.py" in names
        assert "checkin.py" in names
        assert "github_scan.py" in names

    def test_no_sentinel_tags_in_pipeline_stores(self) -> None:
        """REQ-3: Verify via AST that no pipeline store_memory call uses sentinel: tags.

        Complements test_tag_migration.py which scans all source files.
        """
        violations: list[str] = []

        for py_file in _collect_pipeline_files():
            if py_file.name == "__init__.py":
                continue
            source = py_file.read_text()
            if "store_memory" not in source:
                continue

            tree = ast.parse(source)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_store = False
                if isinstance(func, ast.Attribute) and func.attr == "store_memory":
                    is_store = True
                elif isinstance(func, ast.Name) and func.id == "store_memory":
                    is_store = True
                if not is_store:
                    continue

                for kw in node.keywords:
                    if kw.arg != "tags":
                        continue
                    for child in ast.walk(kw.value):
                        if isinstance(child, ast.Constant) and isinstance(child.value, str):
                            if "sentinel:" in child.value:
                                rel = py_file.relative_to(PIPELINES_DIR)
                                violations.append(
                                    f"{rel}:{child.lineno} — {child.value!r}"
                                )

        if violations:
            pytest.fail(
                "Found sentinel: tags in pipeline store_memory() calls:\n"
                + "\n".join(f"  {v}" for v in violations)
            )

    def test_github_scan_stores_metatron_tags(self) -> None:
        """github_scan.py store_summaries uses metatron: tags."""
        source = (PIPELINES_DIR / "github_scan.py").read_text()
        tree = ast.parse(source)

        metatron_tags_found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "store_memory":
                for kw in node.keywords:
                    if kw.arg != "tags":
                        continue
                    for child in ast.walk(kw.value):
                        if isinstance(child, ast.Constant) and isinstance(child.value, str):
                            if "metatron:" in child.value:
                                metatron_tags_found = True

        assert metatron_tags_found, "github_scan.py should use metatron: tags in store_memory"
