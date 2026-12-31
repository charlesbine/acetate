"""Sound search: the app queues words, the sidecar returns a vector, the app compares."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from acetate import agent, canon, db, embedding_requests, similar
from tests.conftest import add_embedding, add_recording, cluster_vector
from tests.test_embedding_requests import load_script


@pytest.fixture
def path(tmp_path, monkeypatch):
    path = tmp_path / "a.db"
    monkeypatch.setenv("ACETATE_DB", str(path))
    monkeypatch.setattr(embedding_requests, "CLAP_WORKER", tmp_path / "missing.py")
    similar._MAT_CACHE.clear()
    conn = db.connect()
    db.init_db(conn)
    for axis, name in enumerate(("Techno", "Folk")):
        add_recording(conn, name, name, "Song", f"t{axis}")
        add_embedding(conn, name, cluster_vector(axis), "clap-music")
    conn.commit()
    conn.close()
    yield path
    similar._MAT_CACHE.clear()


def fake_stage(loop, monkeypatch, result: int = 0) -> list:
    calls = []

    def run_stage(command):
        calls.append(command)
        if result == 0:
            out = next(a for a in command if a.startswith("--out=")).removeprefix("--out=")
            vector = [float(x) for x in cluster_vector(1)]
            with open(out, "w") as f:
                json.dump({"vectors": [vector]}, f)
        return result

    monkeypatch.setattr(loop, "run_stage", run_stage)
    return calls


def test_search_round_trip_and_repeat(path, monkeypatch) -> None:
    loop = load_script("embed_loop")
    calls = fake_stage(loop, monkeypatch)
    worker_conn = db.connect()
    loop.heartbeat(worker_conn, "idle")
    done = threading.Event()

    def sidecar() -> None:
        while not loop.process_sound_query(worker_conn) and not done.wait(0.05):
            pass

    thread = threading.Thread(target=sidecar)
    thread.start()
    try:
        out = json.loads(agent.run_sound_search(db.connect(), {"description": "-- warm  folk"}))
    finally:
        done.set()
        thread.join()
    assert [r["artist"] for r in out["results"]] == ["Folk", "Techno"]
    assert "--prompt=-- warm folk" in calls[0]

    # A repeat needs neither the model nor a live sidecar.
    loop.heartbeat(worker_conn, "stopped")
    assert len(similar.sound_search(db.connect(), "-- warm folk", 1)) == 1
    assert len(calls) == 1


def test_a_dead_sidecar_fails_at_once_and_a_busy_one_keeps_the_search(path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="not running"):
        embedding_requests.text_vector("warm")
    loop = load_script("embed_loop")
    conn = db.connect()
    loop.heartbeat(conn, "backfill")
    with pytest.raises(RuntimeError, match="stays queued"):
        embedding_requests.text_vector("warm", wait=0)
    fake_stage(loop, monkeypatch, result=loop.BUSY_EXIT)
    assert loop.process_sound_query(conn)
    assert conn.execute("SELECT status FROM sound_queries").fetchone()[0] == "queued"
    fake_stage(loop, monkeypatch)
    assert loop.process_sound_query(conn)
    vector = np.frombuffer(embedding_requests.text_vector("warm", wait=0), dtype=np.float32)
    assert vector.argmax() == 1


def test_a_failed_search_reports_and_can_be_retried(path, monkeypatch) -> None:
    loop = load_script("embed_loop")
    conn = db.connect()
    loop.heartbeat(conn, "idle")
    with pytest.raises(RuntimeError, match="stays queued"):
        embedding_requests.text_vector("warm", wait=0)
    fake_stage(loop, monkeypatch, result=1)
    loop.process_sound_query(conn)
    assert conn.execute("SELECT status FROM sound_queries").fetchone()[0] == "error"
    with pytest.raises(RuntimeError, match="stays queued"):
        embedding_requests.text_vector("warm", wait=0)
    assert conn.execute("SELECT status FROM sound_queries").fetchone()[0] == "queued"


def test_the_queue_is_bounded(path) -> None:
    conn = db.connect()
    load_script("embed_loop").heartbeat(conn, "idle")
    for i in range(embedding_requests.MAX_SOUND_QUERIES):
        with pytest.raises(RuntimeError, match="stays queued"):
            embedding_requests.text_vector(f"q{i}", wait=0)
    with pytest.raises(RuntimeError, match="too many"):
        embedding_requests.text_vector("one more", wait=0)
    with pytest.raises(RuntimeError, match="1–300"):
        embedding_requests.text_vector("x" * 301)


def test_a_checkout_without_the_sidecar_runs_the_worker_directly(path, monkeypatch) -> None:
    script = path.parent / "clap_worker.py"
    script.touch()
    monkeypatch.setattr(embedding_requests, "CLAP_WORKER", script)
    codes = [embedding_requests.BUSY_EXIT, 0]

    def run(command, **_):
        assert command[:4] == ["uv", "run", str(script), "textvec"]
        with open(command[-1].removeprefix("--out="), "w") as f:
            json.dump({"vectors": [[1.0, 2.0]]}, f)
        return SimpleNamespace(returncode=codes.pop(0))

    monkeypatch.setattr(embedding_requests.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="another audio job"):
        embedding_requests.text_vector("warm")
    conn = db.connect()
    # Nothing is left queued, and no heartbeat pretends that a sidecar exists.
    assert conn.execute("SELECT COUNT(*) FROM sound_queries").fetchone()[0] == 0
    assert np.frombuffer(embedding_requests.text_vector("warm"), np.float32).tolist() == [1, 2]
    assert embedding_requests.worker_status(conn)["state"] == "unknown"


def test_one_shot_runs_finish_their_request_without_a_heartbeat(path, monkeypatch) -> None:
    loop = load_script("embed_loop")
    other = db.connect()  # sees only what the one-shot run has committed
    key = canon.recording_key("Techno", "Song")
    add_recording(other, key, "Techno", "Song", "t9")
    clip = path.parent / "clip.mp3"
    clip.touch()
    other.execute(
        "INSERT INTO audio_cache(recording_key,status,path) VALUES(?,'fetched',?)", (key, clip.name)
    )
    for model in ("discogs-effnet", "discogs400"):
        add_embedding(other, key, cluster_vector(0), model)
    other.commit()
    embedding_requests.enqueue(["Techno - Song"], requested_by="test")
    status = "SELECT status FROM embedding_requests"
    seen = []

    def run_stage(command):
        # Workers open their own connection, so the controller must not hold a write.
        seen.append(other.execute(status).fetchone()[0])
        add_embedding(other, key, cluster_vector(0), "clap-music")
        other.commit()
        return 0

    monkeypatch.setattr(loop, "run_stage", run_stage)
    monkeypatch.setattr("sys.argv", ["embed_loop.py", "--once", "--local"])
    assert loop.main() == 0
    assert seen == ["running"]
    assert other.execute(status).fetchone()[0] == "available"
    assert embedding_requests.worker_status(other)["state"] == "unknown"


def test_a_local_controller_uses_the_isolated_worker_environment(path, monkeypatch) -> None:
    loop = load_script("embed_loop")
    conn = db.connect()
    loop.heartbeat(conn, "idle")
    with pytest.raises(RuntimeError, match="stays queued"):
        embedding_requests.text_vector("warm", wait=0)
    calls = fake_stage(loop, monkeypatch)
    loop.process_sound_query(conn, local=True)
    assert calls[0][:2] == ["uv", "run"]
