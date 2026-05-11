"""Metatron CLI.

Subcommands:
  metatron serve                — run the HTTP API + background poller
  metatron config init          — write a starter config to ~/.config/metatron/config.toml
  metatron config show          — print the resolved config
  metatron seed-feeds <project> <feeds.json>
                                — bulk-add feeds to a project from a JSON file
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from metatron.config import (
    DEFAULT_CONFIG_TEMPLATE,
    ConfigError,
    MetatronConfig,
)

logger = logging.getLogger("metatron.cli")


def _resolve_config_path() -> Path:
    override = os.environ.get("METATRON_CONFIG")
    return Path(override) if override else MetatronConfig.default_config_path()


def _cmd_config_init() -> int:
    path = _resolve_config_path()
    if path.exists():
        print(f"Config already exists: {path}", file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(DEFAULT_CONFIG_TEMPLATE, encoding="utf-8")
    print(f"Wrote starter config to {path}")
    return 0


def _cmd_config_show() -> int:
    path = _resolve_config_path()
    try:
        config = MetatronConfig.from_file()
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1
    print(f"Config path:        {path}")
    print(f"Exists:             {path.exists()}")
    print(f"API host:port:      {config.api.host}:{config.api.port}")
    print(f"API token set:      {'yes' if config.api.api_token else 'no (open)'}")
    print(f"LLM tiebreaker:     {'enabled' if config.llm.enabled else 'disabled'}")
    print(f"LLM model:          {config.llm.model} (via {config.llm.binary} CLI)")
    print(f"Poller enabled:     {config.poller.enabled}")
    print(f"Poller tick:        {config.poller.tick_seconds}s")
    print(f"Feed interval:      {config.poller.default_feed_interval_seconds}s")
    return 0


def _build_judge(config: MetatronConfig) -> "BatchJudge":
    from metatron.llm import BatchJudge as _Judge

    if not config.llm.enabled:
        class _Disabled(_Judge):
            @property
            def enabled(self) -> bool:  # type: ignore[override]
                return False

            def cluster(self, items):  # type: ignore[override]
                return []

        return _Disabled(model=config.llm.model, binary=config.llm.binary)
    return _Judge(
        model=config.llm.model,
        binary=config.llm.binary,
        idle_timeout=config.llm.idle_timeout_seconds,
    )


def _cmd_serve() -> int:
    import uvicorn

    from metatron.api import create_app
    from metatron.db import Database, default_db_path
    from metatron.llm import BatchJudge
    from metatron.poller import Poller

    try:
        config = MetatronConfig.from_file()
    except ConfigError as e:
        print(f"Configuration error: {e}", file=sys.stderr)
        return 1

    db_path = Path(config.database.path) if config.database.path else default_db_path()
    db = Database(path=db_path)
    judge = _build_judge(config)
    poller = Poller(
        db=db,
        judge=judge,
        tick_seconds=config.poller.tick_seconds,
        feed_timeout_seconds=config.poller.feed_timeout_seconds,
    )
    app = create_app(config=config, db=db, judge=judge, poller=poller)

    uvicorn.run(
        app,
        host=config.api.host,
        port=config.api.port,
        log_level="info",
    )
    return 0


def _cmd_seed_feeds(project_name: str, feeds_path: str) -> int:
    from metatron.db import Database, default_db_path

    path = Path(feeds_path)
    if not path.exists():
        print(f"feeds file not found: {path}", file=sys.stderr)
        return 1
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"feeds file not valid JSON: {e}", file=sys.stderr)
        return 1
    feeds = data.get("feeds", data if isinstance(data, list) else [])
    if not feeds:
        print("no feeds found in input", file=sys.stderr)
        return 1

    config = MetatronConfig.from_file()
    db_path = Path(config.database.path) if config.database.path else default_db_path()
    db = Database(path=db_path)

    existing = next(
        (p for p in db.list_projects() if p["name"] == project_name), None
    )
    if existing is None:
        project = db.create_project(project_name)
    else:
        project = existing
    project_id = project["id"]

    added = 0
    skipped = 0
    for feed in feeds:
        url = feed.get("url")
        name = feed.get("name") or url
        category = feed.get("category", "")
        if not url:
            skipped += 1
            continue
        try:
            db.add_feed(
                project_id=project_id,
                url=url,
                name=name,
                category=category,
                poll_interval_seconds=int(
                    feed.get(
                        "poll_interval_seconds",
                        config.poller.default_feed_interval_seconds,
                    )
                ),
            )
            added += 1
        except Exception as e:
            print(f"  skip {url}: {e}", file=sys.stderr)
            skipped += 1
    print(f"Project: {project_name} ({project_id})")
    print(f"Added:   {added}")
    print(f"Skipped: {skipped}")
    return 0


def main(args: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    from metatron import __version__

    parser = argparse.ArgumentParser(
        description="Metatron — multi-project RSS feed manager with cross-outlet deduplication",
    )
    parser.add_argument("--version", action="version", version=f"metatron {__version__}")
    sub = parser.add_subparsers(dest="subcommand")

    sub.add_parser("serve", help="Run the HTTP API + background poller")

    cfg = sub.add_parser("config", help="Config management")
    cfg.add_argument("action", choices=["init", "show"])

    seed = sub.add_parser("seed-feeds", help="Bulk-add feeds to a project from JSON")
    seed.add_argument("project", help="Project name (created if missing)")
    seed.add_argument("feeds_path", help="Path to a JSON file with feeds")

    parsed = parser.parse_args(args)

    if parsed.subcommand == "serve":
        return _cmd_serve()
    if parsed.subcommand == "config":
        if parsed.action == "init":
            return _cmd_config_init()
        if parsed.action == "show":
            return _cmd_config_show()
    if parsed.subcommand == "seed-feeds":
        return _cmd_seed_feeds(parsed.project, parsed.feeds_path)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
