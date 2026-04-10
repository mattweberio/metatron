#!/usr/bin/env bash
# Publish homura-metatron as a pipx-installed CLI.
#
# Contract (see /var/www/sandbox/PUBLISHING.md):
#   1. Preflight  — clean tree, on main
#   2. Build      — (none — pipx installs from source)
#   3. Install    — pipx install --force .
#   4. Restart    — (none — CLI is invoked ad-hoc by the scheduler)
#   5. Verify     — metatron --version
#
# Usage: ./publish.sh [--skip-preflight] [--dry-run]

set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"

DRY_RUN=0
SKIP_PREFLIGHT=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --skip-preflight) SKIP_PREFLIGHT=1 ;;
    --help|-h)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $arg"; exit 1 ;;
  esac
done

run() {
  if [ "$DRY_RUN" = 1 ]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

# ── Preflight ───────────────────────────────────────────────────────────────
if [ "$SKIP_PREFLIGHT" = 0 ]; then
  echo "=== Preflight ==="
  cd "$REPO"

  if [ -n "$(git status --porcelain)" ]; then
    echo "ERROR: working tree is dirty. Commit or stash first." >&2
    git status --short
    exit 1
  fi

  branch=$(git branch --show-current)
  if [ "$branch" != "main" ]; then
    echo "WARNING: on branch '$branch', not 'main'. Publishing anyway."
  fi

  echo "  tree clean, branch=$branch ✓"
fi

# ── Install ─────────────────────────────────────────────────────────────────
echo "=== Install ==="
cd "$REPO"
run pipx install --force "$REPO"

# ── Verify ──────────────────────────────────────────────────────────────────
echo "=== Verify ==="
if [ "$DRY_RUN" = 0 ]; then
  if command -v metatron > /dev/null; then
    version=$(metatron --version 2>&1 || echo unknown)
    echo "  metatron: $version ✓"
  else
    echo "ERROR: metatron not found on PATH after pipx install" >&2
    exit 1
  fi
fi

commit=$(git -C "$REPO" rev-parse --short HEAD)
echo ""
echo "Published homura-metatron @ $commit → $(which metatron 2>/dev/null || echo '???')"
