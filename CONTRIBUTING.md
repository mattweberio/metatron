# Contributing

Metatron is a small Python CLI/API project. Keep changes boring, tested, and
easy to review.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'
python -m pytest -q
```

## Development Rules

- Keep public behavior covered by tests in `tests/`.
- Do not commit local config, databases, `.env` files, build artifacts, or
  package index credentials.
- Prefer deterministic tests. Mock network, RSS, and LLM calls.
- Update `README.md` when user-facing commands, config, or API routes change.
- Update `CHANGELOG.md` for release-worthy changes.

## Release

See `RELEASING.md`. PyPI publishes are permanent; never reuse a version.

