"""Finalize and rerank embedded outside-library recommendation candidates."""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from . import db

EFFNET_MODEL = "discogs-effnet"
STYLE_MODEL = "discogs400"
CLAP_MODEL = "clap-music"
REQUIRED_MODELS = (EFFNET_MODEL, STYLE_MODEL, CLAP_MODEL)

RERANK_BINARY = "acetate-rerank"
RERANK_CRATE = Path(__file__).parent.parent / "reranker-rust"


def finalize(conn: sqlite3.Connection) -> int:
    """Advance preview candidates only after all three model vectors exist."""
    now = db.utcnow()
    cursor = conn.execute(
        """
        UPDATE candidate_recordings
        SET status = 'embedded', updated_at = ?
        WHERE status = 'preview'
          AND EXISTS (SELECT 1 FROM embeddings e
                      WHERE e.recording_key = candidate_recordings.candidate_key
                        AND e.model = 'discogs-effnet')
          AND EXISTS (SELECT 1 FROM embeddings e
                      WHERE e.recording_key = candidate_recordings.candidate_key
                        AND e.model = 'discogs400')
          AND EXISTS (SELECT 1 FROM embeddings e
                      WHERE e.recording_key = candidate_recordings.candidate_key
                        AND e.model = 'clap-music')
        """,
        (now,),
    )
    conn.commit()
    return cursor.rowcount


def _rerank_binary() -> str:
    """The checkout's own build, else one on PATH (the Docker image installs it there)."""
    built = RERANK_CRATE / "target" / "release" / RERANK_BINARY
    found = str(built) if built.exists() else shutil.which(RERANK_BINARY)
    if found is None:
        raise RuntimeError(
            f"{RERANK_BINARY} is not built; run "
            "`cargo build --release --locked --manifest-path reranker-rust/Cargo.toml`"
        )
    return found


def rerank(
    conn: sqlite3.Connection,
    *,
    top_k: int = 10,
    force: bool = False,
) -> dict[str, int]:
    """Blend provenance with library affinity, rebuilding only stale rows.

    The scoring lives in reranker-rust/, which updates conn's database file in
    one transaction of its own: a failure raises and leaves the ranking as it was.
    """
    conn.commit()  # an open write here would lock the reranker out
    path = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
    command = [_rerank_binary(), "run", "--db", path, "--top-k", str(max(1, top_k))]
    if force:
        command.append("--full")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{RERANK_BINARY} failed: {result.stderr.strip()}")
    counts = re.fullmatch(r"ranked (\d+), duplicates (\d+)\n", result.stdout)
    if counts is None:
        raise RuntimeError(f"unexpected {RERANK_BINARY} output: {result.stdout!r}")
    return {"ranked": int(counts[1]), "duplicates": int(counts[2])}


def ranked_candidates(conn: sqlite3.Connection, *, limit: int = 25) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT cr.candidate_key, cr.artist, cr.title,
               rr.provenance_score, rr.effnet_similarity, rr.clap_similarity,
               rr.style_similarity, rr.content_score, rr.combined_score,
               ers.artist AS effnet_neighbor_artist, ers.title AS effnet_neighbor_title,
               crs.artist AS clap_neighbor_artist, crs.title AS clap_neighbor_title,
               (SELECT style FROM recording_styles s
                WHERE s.recording_key = cr.candidate_key AND s.rank = 1) AS top_style
        FROM candidate_rerank rr
        JOIN candidate_recordings cr ON cr.candidate_key = rr.candidate_key
        LEFT JOIN recording_stats ers ON ers.recording_key = rr.effnet_neighbor_key
        LEFT JOIN recording_stats crs ON crs.recording_key = rr.clap_neighbor_key
        WHERE cr.status = 'embedded'
        ORDER BY rr.combined_score DESC, rr.content_score DESC, rr.provenance_score DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(row) for row in rows]


def status(conn: sqlite3.Connection) -> dict[str, int]:
    out = {
        f"candidate_embedding:{row['model']}:{row['status']}": row["n"]
        for row in conn.execute(
            "SELECT model, status, COUNT(*) AS n "
            "FROM candidate_embedding_runs GROUP BY model, status"
        )
    }
    out["candidate_reranked"] = conn.execute("SELECT COUNT(*) FROM candidate_rerank").fetchone()[0]
    return out
