"""The Rust reranker must agree with an independent NumPy calculation of the ranking."""

from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pytest

from acetate import candidate_embeddings, db


def _run(path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [candidate_embeddings._rerank_binary(), args[0], "--db", str(path), *args[1:]],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _seed(path: Path) -> None:
    rng = np.random.default_rng(7)
    conn = db.connect(path)
    db.init_db(conn)
    dims = dict(zip(candidate_embeddings.REQUIRED_MODELS, (1280, 400, 512), strict=True))

    def embed(key: str, models=tuple(dims)) -> None:
        for model in models:
            vector = rng.normal(0.2, 1.0, dims[model]).astype(np.float32)
            conn.execute(
                "INSERT INTO embeddings VALUES(?, ?, ?, ?, '2026-01-01')",
                (key, model, dims[model], vector.tobytes()),
            )

    # Every third recording fails all inclusion rules and must not be a neighbour.
    for i in range(60):
        conn.execute(
            "INSERT INTO recording_stats(recording_key, artist, title, plays, liked, homed) "
            "VALUES(?, ?, 'T', ?, ?, 0)",
            (f"lib-{i:02}-é", f"Artist {i}", 5 if i % 3 == 1 else 4, int(i % 3 == 2)),
        )
        embed(f"lib-{i:02}-é")
    for i in range(12):
        conn.execute(
            "INSERT INTO candidate_recordings(candidate_key, artist, title, status, score) "
            "VALUES(?, 'A', 'T', 'embedded', ?)",
            (f"cand-{i:02}", i * 0.7),
        )
        # The last candidate lacks two spaces and must stay unranked.
        embed(f"cand-{i:02}", tuple(dims) if i < 11 else tuple(dims)[:1])
    conn.execute("INSERT INTO tracks(track_id, isrc) VALUES('t', 'USABC1234567')")
    conn.execute("INSERT INTO track_recording(track_id, recording_key) VALUES('t', 'lib-01-é')")
    conn.execute(
        "INSERT INTO candidate_external_ids(candidate_key, provider, external_id) "
        "VALUES('cand-03', 'isrc', 'USABC1234567')"
    )
    conn.commit()
    conn.close()


def _seeded(tmp_path: Path) -> Path:
    path = tmp_path / "acetate.db"
    _seed(path)
    return path


def _expected(conn: sqlite3.Connection, top_k: int) -> dict[str, tuple[list[str], list[float]]]:
    """Nearest neighbours and scores per rankable candidate, straight from the definition."""

    def unit_vectors(model: str, prefix: str) -> dict[str, np.ndarray]:
        rows = conn.execute(
            "SELECT recording_key, vector FROM embeddings WHERE model=? AND recording_key LIKE ? "
            "ORDER BY recording_key",
            (model, f"{prefix}-%"),
        )
        vectors = {key: np.frombuffer(blob, np.float32).astype(np.float64) for key, blob in rows}
        return {key: vector / np.linalg.norm(vector) for key, vector in vectors.items()}

    # cand-03 is an ISRC duplicate, cand-11 lacks two spaces but still sets the upper bound.
    ranked = [f"cand-{i:02}" for i in range(11) if i != 3]
    out: dict[str, tuple[list[str], list[float]]] = {key: ([], []) for key in ranked}
    for model in ("discogs-effnet", "clap-music", "discogs400"):
        library = {
            key: vector
            for key, vector in unit_vectors(model, "lib").items()
            if int(key.split("-")[1]) % 3
        }
        for key, vector in unit_vectors(model, "cand").items():
            if key not in out:
                continue
            hits = sorted(((other @ vector, name) for name, other in library.items()), reverse=True)
            out[key][0].append(hits[0][1])
            out[key][1].append(float(np.mean([hit[0] for hit in hits[:top_k]]).clip(0, 1)))
    for key, (_, scores) in out.items():
        index = int(key.split("-")[1])
        content = 0.55 * scores[0] + 0.30 * scores[1] + 0.15 * scores[2]
        scores += [content, 0.45 * index / 11 + 0.55 * content]
    return out


@pytest.mark.parametrize("top_k", [1, 10, 500])
def test_scores_match_the_definition(tmp_path: Path, top_k: int) -> None:
    path = _seeded(tmp_path)
    conn = db.connect(path)
    assert candidate_embeddings.rerank(conn, top_k=top_k) == {"ranked": 10, "duplicates": 1}

    rows = conn.execute(
        "SELECT candidate_key, effnet_neighbor_key, clap_neighbor_key, style_neighbor_key, "
        "effnet_similarity, clap_similarity, style_similarity, content_score, combined_score "
        "FROM candidate_rerank"
    ).fetchall()
    expected = _expected(conn, top_k)
    assert {row[0] for row in rows} == set(expected)
    for row in rows:
        neighbors, scores = expected[row[0]]
        assert list(row[1:4]) == neighbors
        assert list(row[4:]) == pytest.approx(scores, abs=1e-6)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    duplicate = conn.execute(
        "SELECT library_recording_key, method, external_id FROM candidate_duplicates"
    ).fetchall()
    assert [tuple(row) for row in duplicate] == [("lib-01-é", "isrc", "USABC1234567")]


def test_rerank_commits_the_callers_pending_write(tmp_path: Path) -> None:
    conn = db.connect(_seeded(tmp_path))
    conn.execute("UPDATE candidate_recordings SET score=3 WHERE candidate_key='cand-05'")
    assert conn.in_transaction
    assert candidate_embeddings.rerank(conn)["ranked"] == 10
    score = "SELECT provenance_score FROM candidate_rerank WHERE candidate_key='cand-05'"
    assert conn.execute(score).fetchone()[0] == 3


def test_missing_binary_says_how_to_build_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = db.connect(_seeded(tmp_path))
    monkeypatch.setattr(candidate_embeddings, "RERANK_CRATE", tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="cargo build --release"):
        candidate_embeddings.rerank(conn)


def test_ranked_prints_the_same_order(tmp_path: Path) -> None:
    path = _seeded(tmp_path)
    assert _run(path, "run").returncode == 0
    lines = _run(path, "ranked", "--limit", "4").stdout.splitlines()
    expected = candidate_embeddings.ranked_candidates(db.connect(path), limit=4)
    assert lines[0].split("\t")[:3] == ["artist", "title", "combined"]
    assert [line.split("\t")[2] for line in lines[1:]] == [
        f"{row['combined_score']:.3f}" for row in expected
    ]
    assert [line.split("\t")[5] for line in lines[1:]] == [
        row["effnet_neighbor_artist"] for row in expected
    ]


def test_failure_changes_nothing(tmp_path: Path) -> None:
    path = _seeded(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute(
        "UPDATE embeddings SET vector=x'0102' WHERE recording_key='cand-04' AND model='clap-music'"
    )
    conn.commit()
    with pytest.raises(RuntimeError, match="cand-04"):
        candidate_embeddings.rerank(conn)
    assert conn.execute("SELECT COUNT(*) FROM candidate_rerank").fetchone() == (0,)
    # The ISRC exclusion belongs to the same transaction.
    assert conn.execute("SELECT COUNT(*) FROM candidate_duplicates").fetchone() == (0,)


def test_refuses_missing_and_outdated_databases(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    assert _run(missing, "run").returncode == 1
    assert not missing.exists()
    path = _seeded(tmp_path)
    conn = sqlite3.connect(path)
    conn.execute("ALTER TABLE candidate_rerank DROP COLUMN input_fingerprint")
    conn.commit()
    result = _run(path, "run")
    assert result.returncode == 1
    assert "migrate" in result.stderr


def test_database_comes_from_the_environment_unless_given(tmp_path: Path) -> None:
    path = _seeded(tmp_path)
    env = {"ACETATE_DB": str(path)}
    result = subprocess.run(
        [candidate_embeddings._rerank_binary(), "run"], capture_output=True, text=True, env=env
    )
    assert result.stdout == "ranked 10, duplicates 1\n", result.stderr
    missing = [candidate_embeddings._rerank_binary(), "run", "--db", str(tmp_path / "missing.db")]
    assert subprocess.run(missing, capture_output=True, env=env).returncode == 1
