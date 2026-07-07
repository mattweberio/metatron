# Releasing Metatron

Metatron ships to PyPI as `metatron-cli`; the installed command is `metatron`.
The plain `metatron` package name is already taken on PyPI.

## Preconditions

- Python 3.12 or newer.
- A clean `main` branch.
- PyPI credentials configured for Twine, preferably an API token in
  `~/.pypirc` or `TWINE_USERNAME=__token__` plus `TWINE_PASSWORD`.
- Build tools installed:

```bash
python3 -m pip install -U build twine
```

## Dry Run

```bash
python3 -m pip install -e '.[dev]'
python3 -m pytest -q
./release.sh
```

The default release script path builds an sdist and wheel, runs
`twine check`, and prints the exact upload command without publishing.

## Publish

1. Update the version in `pyproject.toml` and `src/metatron/__init__.py`.
2. Update `CHANGELOG.md`.
3. Commit the release changes.
4. Run:

```bash
./release.sh --upload
```

For TestPyPI:

```bash
./release.sh --test
```

## Verify

```bash
python3 -m pipx install --force metatron-cli
metatron --version
python3 - <<'PY'
import urllib.request, json
data = json.load(urllib.request.urlopen('https://pypi.org/pypi/metatron-cli/json'))
print(data['info']['version'])
PY
```

