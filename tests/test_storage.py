"""The preview cache stays bounded, and evicted clips come back when played."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from acetate import audio, candidate_audio, cli, db, storage, web
from tests.conftest import add_embedding, add_recording, cluster_vector
from tests.test_embedding_requests import load_script

BYTES = b"ID3" + b"x" * 12_000


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("ACETATE_DB", str(tmp_path / "a.db"))
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", "0")
    monkeypatch.setattr(audio, "_get_json", no_network)
    monkeypatch.setattr(audio.requests, "get", no_network)
    conn = db.connect()
    db.init_db(conn)
    yield conn
    conn.close()


def no_network(*args, **kwargs):
    raise AssertionError("unexpected provider request")


def clip(conn, key, models=storage.MODELS, source="deezer_isrc", mtime=1):
    add_recording(conn, key, "Artist", "Track", key)
    digest = hashlib.sha1(key.encode()).hexdigest()
    relative = f"audio/previews/{digest[:2]}/{digest}.mp3"
    path = db.db_path().parent / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BYTES)
    os.utime(path, (mtime, mtime))
    conn.execute(
        "INSERT INTO audio_cache(recording_key,status,path,source,source_id) "
        "VALUES(?,'fetched',?,?,'42')",
        (key, relative, source),
    )
    for model in models:
        add_embedding(conn, key, cluster_vector(0), model)
    conn.commit()
    return path


def queue(conn, key):
    conn.execute(
        "INSERT INTO embedding_requests(recording_key,artist,title,kind,requested_by,status,requested_at,updated_at) "
        "VALUES(?,'Artist','Track','library','test','queued','now','now')",
        (key,),
    )
    conn.commit()


def serve(monkeypatch, content=BYTES, content_type="audio/mpeg"):
    """Answer Deezer and iTunes lookups, and return the URLs that were requested."""
    seen = []

    def get_json(url, **params):
        seen.append(url)
        if url == audio.ITUNES_LOOKUP:
            return {"results": [{"previewUrl": "https://test/clip"}]}
        return {"id": 42, "preview": "https://test/clip"}

    monkeypatch.setattr(audio, "_get_json", get_json)
    monkeypatch.setattr(
        audio.requests,
        "get",
        lambda *a, **k: SimpleNamespace(
            content=content, headers={"Content-Type": content_type}, raise_for_status=lambda: None
        ),
    )
    return seen


def test_cleanup_removes_only_finished_idle_clips_and_keeps_every_record(
    conn, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", "0")
    complete = clip(conn, "complete")
    unfinished = clip(conn, "unfinished", storage.MODELS[:2])
    requested = clip(conn, "requested")
    queue(conn, "requested")
    recent = clip(conn, "recent")
    os.utime(recent)
    unknown = complete.parent / "orphan.mp3"
    unknown.write_bytes(BYTES)
    vectors = conn.execute("SELECT count(*) FROM embeddings").fetchone()[0]

    result = storage.prune_previews(conn, tmp_path)

    assert result["removed_files"] == 1
    assert result["removed_bytes"] == result["unknown_bytes"] == len(BYTES)
    assert not complete.exists()
    assert all(p.exists() for p in (unfinished, requested, recent, unknown))
    assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == vectors
    assert conn.execute("SELECT count(*) FROM audio_cache").fetchone()[0] == 4


def test_cleanup_stops_at_the_budget_and_takes_the_oldest_first(conn, tmp_path, monkeypatch):
    old, newer = clip(conn, "old", mtime=1), clip(conn, "newer", mtime=2)
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", str(len(BYTES)))
    assert storage.prune_previews(conn, tmp_path)["removed_files"] == 1
    assert not old.exists() and newer.exists()


def test_an_empty_setting_means_the_default(conn, tmp_path, monkeypatch) -> None:
    # docker-compose.yml passes unset variables through as empty strings.
    path = clip(conn, "kept")
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", "")
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", "")
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**40))
    storage.require_space(tmp_path)
    assert storage.prune_previews(conn, tmp_path)["removed_files"] == 0
    assert path.exists()


@pytest.mark.parametrize("source", ["deezer_isrc", "itunes_search"])
def test_playing_an_evicted_clip_downloads_it_again(conn, monkeypatch, source) -> None:
    path = clip(conn, "refill", source=source)
    path.unlink()
    seen = serve(monkeypatch)

    response = TestClient(web.app).get(f"/preview/{path.parent.name}/{path.name}")

    assert response.status_code == 200 and response.content == BYTES
    assert len(seen) == 1
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_playing_a_cached_clip_keeps_it_through_the_next_cleanup(
    conn, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", "0")
    path = clip(conn, "played")
    url = f"/preview/{path.parent.name}/{path.name}"
    assert TestClient(web.app).get(url).status_code == 200
    assert storage.prune_previews(conn, tmp_path)["removed_files"] == 0


@pytest.mark.parametrize(
    "bad", [(b"stub", "audio/mpeg"), (b"<html>" * 3000, "text/html; charset=utf-8")]
)
def test_playback_errors_are_temporary_and_unknown_clips_are_missing(
    conn, monkeypatch, bad
) -> None:
    client = TestClient(web.app)
    assert client.get(f"/preview/00/{'0' * 40}.mp3").status_code == 404
    path = clip(conn, "broken")
    path.unlink()
    serve(monkeypatch, *bad)
    response = client.get(f"/preview/{path.parent.name}/{path.name}")
    assert response.status_code == 503 and response.headers["Retry-After"] == "60"
    assert not path.exists()


def test_low_space_plays_cached_clips_and_spends_no_attempts(conn, tmp_path, monkeypatch) -> None:
    path = clip(conn, "cached")
    relative = path.relative_to(tmp_path).as_posix()
    add_recording(conn, "waiting", "Artist", "Waiting", "waiting", plays=9)
    conn.commit()
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", str(2**80))

    assert audio.refill_preview(conn, relative) == path
    path.unlink()
    with pytest.raises(storage.StoragePressure):
        audio.refill_preview(conn, relative)
    result = CliRunner().invoke(cli.app, ["embed", "fetch"])
    assert result.exit_code == 0, result.output
    assert "1 deferred" in result.output
    assert conn.execute("SELECT sum(attempts) FROM audio_cache").fetchone()[0] == 0


@pytest.mark.parametrize("free_checks", [0, 1])
def test_low_space_defers_candidates_without_spending_attempts(
    conn, monkeypatch, free_checks
) -> None:
    row = {"external_id": "1", "candidate_key": "c", "preview_url": None}
    monkeypatch.setattr(candidate_audio, "_candidate_rows", lambda *a, **k: [row] * 3)
    monkeypatch.setattr(candidate_audio, "_record_failure", lambda *a, **k: None)
    free = iter([1] * free_checks + [0] * 3)  # space may run out during the batch
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", "1")
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=next(free)))

    def refresh(_id):
        raise audio.requests.RequestException("provider error")

    counts = candidate_audio.fetch_previews(conn, refresh=refresh, workers=1)
    assert (counts["deferred"], counts["error"]) == (3 - free_checks, free_checks)


def test_the_candidate_command_reports_a_full_disk(conn, monkeypatch) -> None:
    row = {"external_id": "1", "candidate_key": "c", "preview_url": None}
    monkeypatch.setattr(candidate_audio, "_candidate_rows", lambda *a, **k: [row])
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", str(2**80))
    result = CliRunner().invoke(cli.app, ["candidates", "fetch-previews"])
    assert result.exit_code == 0, result.output
    assert "1 deferred" in result.output


def test_a_clip_played_during_cleanup_is_kept(conn, tmp_path, monkeypatch) -> None:
    path = clip(conn, "contested")
    relative = path.relative_to(tmp_path).as_posix()
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", "0")
    plan = storage.preview_plan

    def played_after_the_plan(*args, **kwargs):
        chosen = plan(*args, **kwargs)
        assert [rel for rel, _ in chosen["remove"]] == [relative]
        audio.refill_preview(conn, relative)
        return chosen

    monkeypatch.setattr(storage, "preview_plan", played_after_the_plan)
    assert storage.prune_previews(conn, tmp_path)["removed_files"] == 0
    assert path.exists()


def test_playback_waits_while_cleanup_decides_on_a_clip(conn, tmp_path) -> None:
    path = clip(conn, "locked")
    relative = path.relative_to(tmp_path).as_posix()
    with ThreadPoolExecutor() as pool:
        with storage.file_lock(tmp_path):
            play = pool.submit(audio.refill_preview, conn, relative)
            with pytest.raises(TimeoutError):
                play.result(timeout=0.2)
            assert path.stat().st_mtime == 1
        assert play.result(timeout=5) == path


def test_an_unreadable_lock_file_still_plays_and_refills(conn, tmp_path, monkeypatch) -> None:
    path = clip(conn, "readonly")
    lock = tmp_path / ".preview-cache.lock"
    lock.touch(mode=0o400)
    url = f"/preview/{path.parent.name}/{path.name}"
    client = TestClient(web.app)
    assert client.get(url).status_code == 200
    path.unlink()
    serve(monkeypatch)
    assert client.get(url).status_code == 200


def test_a_requested_candidates_clip_plays_from_the_library_folder(conn, monkeypatch) -> None:
    path = clip(conn, "asked")
    conn.execute(
        "INSERT INTO candidate_recordings(candidate_key,artist,title,status,first_seen,"
        "last_seen,updated_at) VALUES('cand','Artist','Track','preview','now','now','now')"
    )
    conn.execute(
        "INSERT INTO candidate_audio(candidate_key,status,source,source_id,path,updated_at) "
        "SELECT 'cand',status,source,source_id,path,'now' FROM audio_cache"
    )
    conn.execute("DELETE FROM audio_cache")
    conn.commit()
    path.unlink()
    serve(monkeypatch)
    url = web._preview_url(conn, "cand", "candidate")
    assert TestClient(web.app).get(url).content == BYTES


def test_low_space_does_not_use_up_a_requested_tracks_attempts(conn, monkeypatch) -> None:
    add_recording(conn, "wanted", "Artist", "Track", "wanted")
    queue(conn, "wanted")
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", str(2**80))
    assert load_script("embed_loop").process_one(conn)
    row = conn.execute("SELECT status,attempts,error FROM embedding_requests").fetchone()
    assert tuple(row)[:2] == ("error", 0) and "paused" in row["error"]


@pytest.mark.parametrize("value", ["2GiB", "-1"])
def test_a_bad_limit_deletes_nothing_and_pauses_downloads(conn, tmp_path, monkeypatch, value):
    path = clip(conn, "safe")
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", value)
    with pytest.raises(OSError, match="whole number of bytes"):  # the sidecar's loop survives this
        storage.prune_previews(conn, tmp_path)
    assert path.exists()
    monkeypatch.setenv("ACETATE_MIN_FREE_BYTES", value)
    with pytest.raises(storage.StoragePressure, match="whole number of bytes"):
        storage.require_space(tmp_path)


@pytest.mark.parametrize("error", [None, sqlite3.OperationalError("database is locked")])
def test_the_idle_sidecar_cleans_up_and_survives_a_locked_database(
    conn, monkeypatch, capsys, error
) -> None:
    path = clip(conn, "idle")
    monkeypatch.setenv("ACETATE_PREVIEW_CACHE_BYTES", "0")
    loop = load_script("embed_loop")
    if error:
        monkeypatch.setattr(loop, "prune_previews", lambda *a: (_ for _ in ()).throw(error))
    monkeypatch.setattr(loop, "run_stage", lambda command: 0)
    monkeypatch.setattr(sys, "argv", ["embed_loop.py"])

    class Stop(Exception):
        pass

    def stop(_seconds):
        raise Stop

    monkeypatch.setattr(loop.time, "sleep", stop)
    with pytest.raises(Stop):  # reached the end of the pass
        loop.main()
    assert path.exists() == bool(error)
    assert ("cleanup deferred" in capsys.readouterr().out) == bool(error)
