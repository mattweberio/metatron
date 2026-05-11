"""Claude CLI wrapper for the dedup tiebreaker.

The CLI overhead (~5-10s per `claude -p` invocation) makes per-pair LLM
calls infeasible at any real scale. So we batch: one prompt per refresh
asks Claude to identify clusters across the full candidate set + recent
history. The model returns ``{"groups": [[id, id, ...], ...]}`` where
each inner list groups article IDs that report the same story.
"""

from __future__ import annotations

import json
import logging
import os
import re
import select
import shutil
import subprocess
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ClusterItem:
    """One item passed into the batch judge.

    ``ref_id`` is whatever the caller wants the model to echo back — usually
    the article's database id, or a fresh hash for new candidates that
    aren't in the DB yet.
    """

    ref_id: str
    title: str
    summary: str
    source: str


@dataclass
class ClusterGroup:
    ref_ids: list[str]


class BatchJudge:
    """Run `claude -p` once per refresh to cluster items by same-story."""

    DEFAULT_MODEL = "sonnet"
    # Idle window: kill the subprocess only if nothing has been written to
    # stdout/stderr for this many seconds. A productive call that runs for
    # 10 minutes is fine; a stuck call that's been silent for 2 minutes is not.
    DEFAULT_IDLE_TIMEOUT = 120.0

    def __init__(
        self,
        *,
        model: str | None = None,
        binary: str | None = None,
        idle_timeout: float | None = None,
    ) -> None:
        self.model = model or self.DEFAULT_MODEL
        self.binary = binary or "claude"
        self.idle_timeout = idle_timeout or self.DEFAULT_IDLE_TIMEOUT

    @property
    def enabled(self) -> bool:
        return shutil.which(self.binary) is not None

    def cluster(self, items: list[ClusterItem]) -> list[ClusterGroup]:
        """Return groups of ref_ids that belong to the same story.

        Items not appearing in any returned group are singletons (their own
        cluster). On any failure (CLI missing, idle stall, parse error)
        returns an empty list — caller should treat that as "no LLM
        groupings learned" and rely on the cheap layers only.
        """
        if not items or len(items) < 2:
            return []

        prompt = _format_batch_prompt(items)
        try:
            proc = subprocess.Popen(
                [
                    self.binary,
                    "-p",
                    "--model",
                    self.model,
                    "--output-format",
                    "json",
                    prompt,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,  # read bytes so partial UTF-8 mid-stream is fine
            )
        except FileNotFoundError:
            logger.warning("Claude CLI not found on PATH (looked for %s)", self.binary)
            return []

        stdout_chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        idle_killed = False
        last_output = time.monotonic()

        # Stream the pipes, watching for inactivity. A productive call that
        # keeps producing output (even slowly) is allowed to run as long as
        # it needs; we only intervene when both pipes have been silent for
        # longer than `idle_timeout`.
        for chunk_bytes in _stream_until_idle(
            proc, stdout_chunks, stderr_chunks, self.idle_timeout
        ):
            if chunk_bytes:
                last_output = time.monotonic()
            elapsed_idle = time.monotonic() - last_output
            if elapsed_idle > self.idle_timeout:
                logger.warning(
                    "Claude CLI batch dedup idle for %.0fs — terminating",
                    elapsed_idle,
                )
                _terminate(proc)
                idle_killed = True
                break

        # Drain any remaining buffered output once the process is done.
        try:
            tail_out, tail_err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            _terminate(proc)
            tail_out, tail_err = proc.communicate()
        if tail_out:
            stdout_chunks.append(tail_out)
        if tail_err:
            stderr_chunks.append(tail_err)

        if idle_killed:
            return []
        if proc.returncode != 0:
            stderr_text = b"".join(stderr_chunks).decode("utf-8", "replace")
            logger.warning(
                "Claude CLI batch dedup exited %d: %s",
                proc.returncode,
                stderr_text[:300],
            )
            return []

        stdout_text = b"".join(stdout_chunks).decode("utf-8", "replace")
        return _parse_cli_output(stdout_text)


def _stream_until_idle(
    proc: subprocess.Popen,
    stdout_chunks: list[bytes],
    stderr_chunks: list[bytes],
    idle_timeout: float,
):
    """Yield bytes-read events while the subprocess runs.

    Yields ``b""`` on each tick so the caller can re-evaluate idle elapsed,
    and yields the actual bytes when a pipe produced data. Exits when the
    process terminates.
    """
    pipes = {proc.stdout: stdout_chunks, proc.stderr: stderr_chunks}
    open_fds = [p for p in pipes if p is not None]
    # Make non-blocking so reads can't hang past the select tick.
    for p in open_fds:
        os.set_blocking(p.fileno(), False)

    tick = min(1.0, max(0.1, idle_timeout / 10))
    while open_fds and proc.poll() is None:
        ready, _, _ = select.select(open_fds, [], [], tick)
        if not ready:
            yield b""
            continue
        produced = b""
        for p in ready:
            try:
                chunk = p.read()
            except (OSError, ValueError):
                chunk = None
            if not chunk:
                # EOF or transient empty — drop from poll set if truly closed.
                if proc.poll() is not None:
                    open_fds = [x for x in open_fds if x is not p]
                continue
            pipes[p].append(chunk)
            produced += chunk
        yield produced


def _terminate(proc: subprocess.Popen) -> None:
    """Best-effort shutdown of the CLI subprocess."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


_BATCH_PROMPT_HEADER = """\
You are a news deduplication arbiter. Below is a numbered list of news
articles. Identify which articles report the SAME specific story — same
event, same announcement, same incident. Articles about similar topics
but different specific stories are NOT the same.

For each group of duplicates, list the IDs of every article in that
group. Articles not in any group are unique stories on their own; you
do not need to list them.

Respond with ONLY a JSON object on a single line. The "groups" key holds
an array of arrays; each inner array contains the IDs (as strings) of
articles in one same-story cluster. If you find no duplicates, return
{"groups": []}.

Example response:
{"groups": [["A1", "B3", "C7"], ["D2", "E5"]]}

Articles:
"""


def _format_batch_prompt(items: list[ClusterItem]) -> str:
    lines = [_BATCH_PROMPT_HEADER]
    for it in items:
        summary = (it.summary or "").replace("\n", " ").strip()[:300]
        lines.append(
            f"\n[{it.ref_id}] ({it.source}) {it.title}"
            + (f"\n   {summary}" if summary else "")
        )
    return "".join(lines)


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_cli_output(stdout: str) -> list[ClusterGroup]:
    if not stdout.strip():
        return []
    try:
        envelope = json.loads(stdout.strip())
    except json.JSONDecodeError:
        return []
    if envelope.get("is_error"):
        logger.warning("Claude CLI returned error: %s", str(envelope.get("result", ""))[:300])
        return []
    result_text = envelope.get("result") or ""
    return _parse_groups(result_text)


def _parse_groups(text: str) -> list[ClusterGroup]:
    if not text:
        return []
    match = _JSON_OBJ_RE.search(text)
    payload = match.group(0) if match else text
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        logger.warning("Failed to parse model response as JSON: %s", text[:200])
        return []
    raw_groups = data.get("groups", [])
    if not isinstance(raw_groups, list):
        return []
    result: list[ClusterGroup] = []
    for group in raw_groups:
        if isinstance(group, list) and len(group) >= 2:
            ids = [str(x) for x in group if isinstance(x, (str, int))]
            if len(ids) >= 2:
                result.append(ClusterGroup(ref_ids=ids))
    return result
