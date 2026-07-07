# Claude Notes

Follow `AGENTS.md`. This repository is public and distributed on PyPI as
`metatron-cli`.

Useful commands:

```bash
python3 -m pip install -e '.[dev]'
python3 -m pytest -q
./release.sh
```

Before suggesting a release, verify that `pyproject.toml`,
`src/metatron/__init__.py`, `README.md`, and `CHANGELOG.md` agree on the
version and published package name.

