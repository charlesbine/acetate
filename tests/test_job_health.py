"""/healthz/jobs must notice the failures that a liveness check cannot."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from acetate import auth, db, operations

NOW = datetime.now(timezone.utc)


def ago(**kw) -> str:
    return (NOW - timedelta(**kw)).isoformat()


@pytest.fixture
def healthy(conn):
    snapshot = {
        "state": "running",
        "recorded_at": NOW.isoformat(),
        "jobs": [{"job": name} for name in ("poll", "backup", "candidate_prep")],
    }
    conn.execute(
        "INSERT INTO kv_state(key,value,updated_at) VALUES(?,?,?)",
        (operations.SCHEDULER_STATE_KEY, json.dumps(snapshot), NOW.isoformat()),
    )
    return conn


def run(conn, job: str, status: str, when: str, result: dict | None = None) -> None:
    conn.execute(
        "INSERT INTO job_run(job,started_at,status,result,error) VALUES(?,?,?,?,'secret detail')",
        (job, when, status, json.dumps(result) if result else None),
    )


def test_a_passing_failure_is_quiet_and_a_lasting_one_is_not(healthy) -> None:
    run(healthy, "poll", "ok", ago(minutes=45))
    run(healthy, "poll", "error", ago(minutes=30))
    run(healthy, "poll", "error", ago(minutes=15))
    assert operations.problems(healthy) == []
    run(healthy, "poll", "error", ago(minutes=0))
    assert operations.problems(healthy) == ["job poll keeps failing"]
    run(healthy, "poll", "ok", ago(minutes=0))
    assert operations.problems(healthy) == []


def test_a_missed_daily_job_counts_after_a_day(healthy) -> None:
    run(healthy, "backup", "ok", ago(hours=26))
    run(healthy, "backup", "error", ago(hours=2))
    assert operations.problems(healthy) == ["job backup keeps failing"]


def test_a_failed_step_inside_an_ok_run_counts(healthy) -> None:
    for hours in (4, 2, 0):
        result = {"preview": {"error": 0}, "rerank": {"error": "not built"}}
        run(healthy, "candidate_prep", "ok", ago(hours=hours), result)
    assert operations.problems(healthy) == ["job candidate_prep keeps failing"]


def test_a_batch_where_everything_failed_counts(healthy) -> None:
    for hours in (4, 2, 0):
        run(healthy, "backup", "ok", ago(hours=hours), {"seeds": 12, "fetched": 11, "error": 1})
        run(healthy, "candidate_prep", "ok", ago(hours=hours), {"resolve": {"seen": 9, "error": 9}})
    assert operations.problems(healthy) == ["job candidate_prep keeps failing"]


def test_downloads_paused_by_a_full_disk_count(healthy) -> None:
    for hours in (4, 2, 0):
        result = {"preview": {"seen": 9, "deferred": 9, "error": 0}}
        run(healthy, "candidate_prep", "ok", ago(hours=hours), result)
    assert operations.problems(healthy) == ["job candidate_prep keeps failing"]


def test_a_poll_that_stops_reporting_counts_after_startup_grace(healthy) -> None:
    def snapshot(started: str) -> None:
        value = {"state": "running", "recorded_at": NOW.isoformat(), "started_at": started}
        healthy.execute("UPDATE kv_state SET value=?", (json.dumps({**value, "jobs": []}),))

    healthy.execute(
        "INSERT INTO job_run(job,started_at,finished_at,status) VALUES('poll',?,?,'ok')",
        (ago(hours=24), ago(hours=24)),
    )
    snapshot(ago(minutes=5))
    assert operations.problems(healthy) == []
    snapshot(ago(hours=30))
    assert operations.problems(healthy) == ["job poll stopped reporting"]


def test_dead_processes_and_failed_searches_count(healthy) -> None:
    healthy.execute(
        "INSERT INTO kv_state(key,value,updated_at) VALUES('embedding_worker','idle',?)",
        (ago(minutes=10),),
    )
    healthy.execute(
        "INSERT INTO sound_queries VALUES('warm','error',NULL,'x',?,?)", (ago(hours=1),) * 2
    )
    later = NOW + timedelta(hours=2)
    assert operations.problems(healthy, later) == [
        "scheduler is stale",
        "embedding sidecar is stale",
        "the last sound search failed",
    ]


def test_endpoint_needs_no_login_and_hides_raw_errors(healthy, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("ACETATE_DB", str(tmp_path / "acetate-test.db"))
    monkeypatch.setenv("ACETATE_AUTH_MODE", "authelia")
    monkeypatch.setattr(auth, "load_credentials", lambda: None)
    healthy.commit()  # importing web migrates the same database
    from acetate import web

    client = TestClient(web.app)
    assert client.get("/healthz/jobs").json() == {"status": "ok", "problems": []}
    for minutes in (30, 15, 0):
        run(healthy, "poll", "error", ago(minutes=minutes))
    healthy.commit()
    response = client.get("/healthz/jobs")
    assert response.status_code == 503
    assert response.json() == {"status": "failing", "problems": ["job poll keeps failing"]}
    assert client.get("/health").status_code == 401
    assert db.db_path().name == "acetate-test.db"
