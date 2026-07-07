# Agent Instructions

These instructions apply to automated coding agents working in this repository.

- Treat this as a public Python package. Do not add private infrastructure
  names, tokens, local paths, customer data, or unpublished roadmap claims.
- Install with `python3 -m pip install -e '.[dev]'` and validate with
  `python3 -m pytest -q`.
- Keep `pyproject.toml` and `src/metatron/__init__.py` versions in sync.
- Use config examples with placeholders only. Do not write real bearer tokens,
  API keys, Slack IDs, npm tokens, or PyPI tokens.
- Update `README.md`, `CHANGELOG.md`, and `RELEASING.md` when commands,
  config, API routes, or release steps change.
- Do not commit generated artifacts: `dist/`, `build/`, `*.egg-info/`,
  `.pytest_cache/`, `.env`, or local SQLite databases.

