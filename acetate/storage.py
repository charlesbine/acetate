"""Bound preview storage without discarding embeddings or unfinished work."""

from __future__ import annotations

import fcntl
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .embedding_guard import slot
from .embedding_requests import MODELS


class StoragePressure(OSError):
    """Retry later without spending a provider's failure budget."""


def _limit(name: str, default: int) -> int:
    """Read a byte limit. A typo pauses the work instead of deleting or failing tracks."""
    value = os.environ.get(name) or str(default)
    if not value.isdecimal():
        raise StoragePressure(f"{name} must be a whole number of bytes, not {value!r}")
    return int(value)


def require_space(root: Path) -> None:
    reserve = _limit("ACETATE_MIN_FREE_BYTES", 10 * 1024**3)
    if shutil.disk_usage(root).free < reserve:
        raise StoragePressure(
            "Preview downloads paused: less than the configured disk reserve is free"
        )


@contextmanager
def file_lock(root: Path):
    """Keep playback and cleanup off the same clip. Held for one touch or delete,
    never while streaming or downloading."""
    with (root / ".preview-cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released on close
        yield


def preview_plan(
    conn: sqlite3.Connection, root: Path, *, budget: int, grace: float = 86400
) -> dict:
    """Choose the oldest completed clips to evict, until the cache fits the budget.

    A clip qualifies once it has every model's vector and no queued or running
    request. Files without a ledger row are counted, never chosen. Ledger rows,
    vectors, provider IDs and paths stay, so playback can download the clip again.
    """
    records: dict[str, list[bool]] = {}
    marks = ",".join("?" * len(MODELS))
    for table, key in (("audio_cache", "recording_key"), ("candidate_audio", "candidate_key")):
        for row in conn.execute(
            f"""
            SELECT a.path,
              (SELECT count(*) FROM embeddings e WHERE e.recording_key=a.{key}
               AND model IN ({marks}) AND dim>0 AND length(vector)=dim*4) AS vectors,
              EXISTS(SELECT 1 FROM embedding_requests r WHERE r.recording_key=a.{key}
                     AND r.status IN ('queued','running')) AS busy
            FROM {table} a WHERE a.status='fetched' AND a.path IS NOT NULL
            """,
            MODELS,
        ):
            done = row["vectors"] == len(MODELS) and not row["busy"]
            records.setdefault(row["path"], []).append(done)
    total = unknown = protected = 0
    eligible = []
    newest = time.time() - grace
    for parent, _dirs, files in os.walk(root / "audio"):
        for name in files:
            path = Path(parent) / name
            if path.is_symlink():
                continue
            stat = path.stat()
            total += stat.st_size
            rel = path.relative_to(root).as_posix()
            if rel not in records:
                unknown += stat.st_size
            elif all(records[rel]) and stat.st_mtime <= newest:
                eligible.append((stat.st_mtime, rel, stat.st_size))
            else:
                protected += stat.st_size
    remaining = total
    remove = []
    for mtime, rel, size in sorted(eligible):
        if remaining <= budget:
            break
        remove.append((rel, mtime))
        remaining -= size
    return {
        "total_bytes": total,
        "unknown_bytes": unknown,
        "protected_bytes": protected,
        "remove": remove,
    }


def prune_previews(conn: sqlite3.Connection, root: Path) -> dict:
    """Evict down to the budget. The caller must hold the "requests" slot."""
    budget = _limit("ACETATE_PREVIEW_CACHE_BYTES", 2 * 1024**3)
    with slot(root) as acquired:
        if not acquired:
            raise RuntimeError("inference is busy")
        # Hold the writer so nothing can queue work for a clip while it is removed.
        conn.execute("BEGIN IMMEDIATE")
        try:
            plan = preview_plan(conn, root, budget=budget)
            files = removed = 0
            for rel, mtime in plan.pop("remove"):
                with file_lock(root):
                    stat = (root / rel).stat()
                    if stat.st_mtime != mtime:  # played or replaced since the plan
                        continue
                    (root / rel).unlink()
                files += 1
                removed += stat.st_size
            return {**plan, "removed_files": files, "removed_bytes": removed}
        finally:
            conn.rollback()
