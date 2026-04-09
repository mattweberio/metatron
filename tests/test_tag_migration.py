"""REQ-8: Regression test — no sentinel: prefix in any store_memory() call in source files.

Scans all Python source files under src/metatron/ to ensure the sentinel: → metatron:
tag migration is complete. Any store_memory() call using sentinel: tags will fail this test.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src" / "metatron"


def _collect_python_files() -> list[Path]:
    """Collect all .py files under src/metatron/."""
    return sorted(SRC_DIR.rglob("*.py"))


def _extract_store_memory_tag_literals(source: str) -> list[tuple[int, str]]:
    """Find string literals containing 'sentinel:' inside store_memory() calls.

    Returns list of (line_number, tag_string) tuples.
    Uses AST parsing for accuracy.
    """
    violations: list[tuple[int, str]] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Match: *.store_memory(...) or store_memory(...)
        func = node.func
        is_store_memory = False
        if isinstance(func, ast.Attribute) and func.attr == "store_memory":
            is_store_memory = True
        elif isinstance(func, ast.Name) and func.id == "store_memory":
            is_store_memory = True
        if not is_store_memory:
            continue

        # Check the 'tags' keyword argument
        for kw in node.keywords:
            if kw.arg != "tags":
                continue
            # Walk the tags value for string literals containing sentinel:
            for child in ast.walk(kw.value):
                if isinstance(child, ast.Constant) and isinstance(child.value, str):
                    if "sentinel:" in child.value:
                        violations.append((child.lineno, child.value))
                # Handle f-strings (JoinedStr)
                elif isinstance(child, ast.JoinedStr):
                    for part in child.values:
                        if isinstance(part, ast.Constant) and isinstance(part.value, str):
                            if "sentinel:" in part.value:
                                violations.append((child.lineno, part.value))

    return violations


class TestNoSentinelTagsInWrites:
    """REQ-8: No sentinel: prefix in any store_memory() call in source files."""

    def test_no_sentinel_tags_in_store_memory_calls(self) -> None:
        """Scan all source files for store_memory() calls using sentinel: tags."""
        all_violations: list[str] = []

        for py_file in _collect_python_files():
            source = py_file.read_text()
            violations = _extract_store_memory_tag_literals(source)
            for lineno, tag in violations:
                rel_path = py_file.relative_to(SRC_DIR.parent.parent)
                all_violations.append(f"{rel_path}:{lineno} — {tag!r}")

        if all_violations:
            msg = (
                "Found sentinel: tags in store_memory() calls "
                "(should use metatron: prefix):\n"
                + "\n".join(f"  {v}" for v in all_violations)
            )
            pytest.fail(msg)

    def test_source_files_exist(self) -> None:
        """Sanity check: ensure we're scanning real source files."""
        files = _collect_python_files()
        assert len(files) > 10, f"Expected >10 source files, found {len(files)}"

    def test_store_memory_calls_exist(self) -> None:
        """Sanity check: ensure store_memory() calls exist somewhere in source."""
        found = False
        for py_file in _collect_python_files():
            source = py_file.read_text()
            if "store_memory(" in source:
                found = True
                break
        assert found, "No store_memory() calls found in source — test may be misconfigured"
