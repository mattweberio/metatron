#!/usr/bin/env bash
# Release metatron to PyPI as the `metatron-cli` distribution.
#
# This is the REGISTRY path (publish.sh is the local-pipx path). It builds a
# clean sdist + wheel and uploads them to PyPI. A PyPI upload is permanent —
# a version number can never be reused — so this script defaults to a dry run
# and only uploads when you pass --upload.
#
# Contract (see /var/www/sandbox/PUBLISHING.md):
#   1. Preflight  — clean tree, on main, build tools present
#   2. Build      — python -m build  (sdist + wheel into dist/)
#   3. Check      — twine check dist/*
#   4. Upload     — twine upload dist/*   (only with --upload; --test → TestPyPI)
#   5. Verify     — print the version that was built
#
# Requires: python -m build, twine  (pip install build twine)
#
# Usage: ./release.sh [--upload] [--test] [--skip-preflight]
#   (no flags)        build + check only, then print the upload command
#   --upload          actually upload to PyPI
#   --test            upload to TestPyPI instead of PyPI (implies upload)
#   --skip-preflight  skip the clean-tree check (emergency only)

set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO"

UPLOAD=0
TEST_PYPI=0
SKIP_PREFLIGHT=0
for arg in "$@"; do
  case "$arg" in
    --upload) UPLOAD=1 ;;
    --test) UPLOAD=1; TEST_PYPI=1 ;;
    --skip-preflight) SKIP_PREFLIGHT=1 ;;
    --help|-h) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

# ── Preflight ───────────────────────────────────────────────────────────────
if [ "$SKIP_PREFLIGHT" = 0 ]; then
  echo "=== Preflight ==="
  if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: working tree is dirty. Commit or stash first." >&2
    git status --short
    exit 1
  fi
  branch=$(git branch --show-current)
  if [ "$branch" != "main" ]; then
    echo "WARNING: on branch '$branch', not 'main'."
  fi
  for tool in build twine; do
    if ! python -m "$tool" --help >/dev/null 2>&1; then
      echo "ERROR: python -m $tool not available. Run: pip install build twine" >&2
      exit 1
    fi
  done
  echo "  tree clean, branch=$branch, build+twine present ✓"
fi

# ── Build ───────────────────────────────────────────────────────────────────
echo "=== Build ==="
rm -rf dist/ build/ src/*.egg-info
python -m build

# ── Check ─────────────────────────────────────────────────────────────────
echo "=== Check ==="
python -m twine check dist/*

# ── Upload ────────────────────────────────────────────────────────────────
version=$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
if [ "$UPLOAD" = 0 ]; then
  echo "=== Upload (skipped — dry run) ==="
  echo "  built metatron-cli $version into dist/"
  echo "  to publish: ./release.sh --upload        (PyPI)"
  echo "              ./release.sh --test           (TestPyPI)"
  exit 0
fi

echo "=== Upload ==="
if [ "$TEST_PYPI" = 1 ]; then
  python -m twine upload --repository testpypi dist/*
else
  python -m twine upload dist/*
fi

# ── Verify ──────────────────────────────────────────────────────────────────
echo ""
echo "Released metatron-cli $version → $([ "$TEST_PYPI" = 1 ] && echo TestPyPI || echo PyPI)"
echo "Install with: pipx install metatron-cli"
