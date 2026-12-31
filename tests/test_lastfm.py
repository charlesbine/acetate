"""Last.fm failures must stay readable, keyless, and must not take saved results down."""

from __future__ import annotations

import json

import pytest
import requests
from loguru import logger

from acetate import agent, genre, jobs, lastfm, lastfm_artists, similar
from tests.conftest import add_recording

KEY = "0123456789abcdef0123456789abcdef"


class Reply:
    def __init__(self, status_code: int, payload=None) -> None:
        self.status_code, self.payload, self.ok = status_code, payload, status_code < 400

    def json(self):
        if self.payload is None:
            raise ValueError("not JSON")
        return self.payload


PRO_REQUIRED = Reply(403, {"error": 33, "message": f"Pro Required: /2.0/?api_key={KEY}"})


@pytest.fixture(autouse=True)
def api_key(monkeypatch) -> None:
    monkeypatch.setenv("LASTFM_API_KEY", KEY)


def answer(monkeypatch, reply) -> None:
    def get(url, params, **_):
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(requests, "get", get)


@pytest.mark.parametrize(
    ("reply", "kind", "text"),
    [
        (PRO_REQUIRED, lastfm.LastfmUnavailable, "Pro subscription"),
        (Reply(200, {"error": 6, "message": f"No {KEY}"}), lastfm.LastfmAPIError, "No <key>"),
        (Reply(502), lastfm.LastfmAPIError, "HTTP 502"),
        (requests.ConnectionError(f"/2.0/?api_key={KEY}"), lastfm.LastfmAPIError, "Connection"),
    ],
)
def test_errors_explain_themselves_without_the_key(monkeypatch, reply, kind, text) -> None:
    answer(monkeypatch, reply)
    with pytest.raises(kind, match=text) as caught:
        lastfm.check()
    assert KEY not in str(caught.value)
    assert isinstance(caught.value, lastfm.LastfmUnavailable) == (reply is PRO_REQUIRED)


@pytest.mark.parametrize(
    "reply",
    [
        PRO_REQUIRED,
        Reply(200, {"error": 29, "message": "Rate limit"}),
        Reply(502),
        requests.ConnectionError(f"/2.0/?api_key={KEY}"),
    ],
)
def test_logged_tracebacks_do_not_show_the_key(monkeypatch, reply) -> None:
    answer(monkeypatch, reply)
    lines: list[str] = []
    sink = logger.add(lines.append, backtrace=True, diagnose=True)
    try:
        lastfm.track_similar("Cher", "Believe")
    except lastfm.LastfmAPIError:
        logger.exception("lookup failed")
    finally:
        logger.remove(sink)
    assert "Believe" in "".join(lines)  # variables really are being printed
    assert KEY not in "".join(lines)


def test_similar_tracks_uses_saved_results_when_the_key_is_refused(monkeypatch, conn) -> None:
    answer(monkeypatch, PRO_REQUIRED)
    seed, other = similar._rkey("Seed", "One"), similar._rkey("Other", "Two")
    add_recording(conn, seed, "Seed", "One", "t1")
    add_recording(conn, other, "Other", "Two", "t2")
    before = json.loads(agent.run_similar(conn, {"query": "Seed - One"}))
    assert "Pro subscription" in before["collaborative_error"]

    conn.execute(
        "INSERT INTO lastfm_similar VALUES(?, 'Other', 'Two', ?, 0.8, '2026-11-01')", (seed, other)
    )
    found = json.loads(agent.run_similar(conn, {"query": "Seed - One"}))
    assert "collaborative_error" not in found
    assert "saved" in found["collaborative_note"]
    assert [(r["artist"], r["in_library"], r["as_of"]) for r in found["collaborative"]] == [
        ("Other", True, "2026-11-01")
    ]
    # Without a key, nothing may be sent at all.
    answer(monkeypatch, AssertionError("must not call Last.fm"))
    monkeypatch.setenv("LASTFM_API_KEY", "")
    assert similar.collaborative(conn, "Seed", "One")[0]["title"] == "Two"


def test_backfill_reports_a_refused_key_even_with_nothing_to_tag(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ACETATE_DB", str(tmp_path / "a.db"))
    answer(monkeypatch, PRO_REQUIRED)
    with pytest.raises(lastfm.LastfmUnavailable):
        jobs.run_backfill()
    monkeypatch.delenv("LASTFM_API_KEY")
    assert "skipped" in jobs.run_backfill()


def test_a_refused_key_stops_tagging_instead_of_failing_every_track(monkeypatch, conn) -> None:
    answer(monkeypatch, PRO_REQUIRED)
    rows = [{"track_id": f"t{i}", "artist_name": "A", "track_name": str(i)} for i in range(3)]
    add_recording(conn, "a", "A", "0", "t0")
    for _ in range(3):
        for harvest in (
            lambda: genre._run_tagging(conn, rows),
            lambda: similar.cache_lastfm(conn),
            lambda: lastfm_artists.harvest(conn, pause_s=0),
        ):
            with pytest.raises(lastfm.LastfmUnavailable):
                harvest()
    for table in ("lastfm_tag_runs", "lastfm_track_runs", "lastfm_artist_cache"):
        assert [r[0] for r in conn.execute(f"SELECT attempts FROM {table}")] == [0]


def test_a_seed_can_be_named_without_the_dash(conn) -> None:
    add_recording(conn, "a", "Jon Hopkins", "Emerald Rush", "t1", plays=3)
    add_recording(conn, "b", "Jon Hopkins", "Open Eye Signal", "t2", plays=90)
    for query in ("jon hopkins emerald rush", "Jon Hopkins - Emerald Rush", "emerald hopkins"):
        assert similar.find_recording(conn, query)["recording_key"] == "a"
    assert similar.find_recording(conn, "jon hopkins")["recording_key"] == "b"
    assert similar.find_recording(conn, "jon hopkins nonsense") is None
