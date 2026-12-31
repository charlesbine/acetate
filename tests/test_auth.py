import json
from types import SimpleNamespace

import pytest
import requests
from spotipy.oauth2 import SpotifyOAuth, SpotifyOauthError
from typer.testing import CliRunner

from acetate import auth, cli


def test_load_credentials_prefers_env_local(tmp_path, monkeypatch) -> None:
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=from-env\n")
    (tmp_path / ".env.local").write_text("OPENROUTER_API_KEY=from-local\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    auth.load_credentials()

    assert auth.os.environ["OPENROUTER_API_KEY"] == "from-local"


def test_op_reference_resolves_when_cli_is_available(monkeypatch) -> None:
    ref = "op://Personal/OpenRouter/acetate"
    monkeypatch.setenv("OPENROUTER_API_KEY", ref)
    monkeypatch.setattr(auth.shutil, "which", lambda command: "/usr/local/bin/op")
    monkeypatch.setattr(
        auth.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="resolved-key\n", stderr=""),
    )
    auth._OP_CACHE.clear()

    auth._resolve_op_refs()

    assert auth.os.environ["OPENROUTER_API_KEY"] == "resolved-key"


def test_op_reference_is_unset_when_cli_is_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "op://Personal/OpenRouter/acetate")
    monkeypatch.setattr(auth.shutil, "which", lambda command: None)
    auth._OP_CACHE.clear()

    auth._resolve_op_refs()

    assert "OPENROUTER_API_KEY" not in auth.os.environ


class _TokenEndpoint:
    """Stands in for Spotify's token endpoint: refreshes fail, new logins work."""

    def __init__(self, refresh_error: str) -> None:
        self.refresh_error = refresh_error
        self.grants: list[str] = []

    def post(self, url, data, **kwargs):
        self.grants.append(data["grant_type"])
        response = requests.Response()
        if data["grant_type"] == "refresh_token":
            response.status_code = 400
            body = {"error": self.refresh_error, "error_description": "Refresh token revoked"}
        else:
            response.status_code = 200
            body = {"access_token": "new", "refresh_token": "new-refresh", "expires_in": 3600}
        response._content = json.dumps(body).encode()
        return response


@pytest.fixture
def expired_login(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ACETATE_DB", str(tmp_path / "acetate.db"))
    for key in auth.REQUIRED_ENV:
        monkeypatch.setenv(key, "http://127.0.0.1:8888/callback")
    monkeypatch.setattr(auth, "load_credentials", lambda: None)
    monkeypatch.setattr(SpotifyOAuth, "get_auth_response", lambda self: "code")
    monkeypatch.setattr(
        auth.spotipy.Spotify,
        "me",
        lambda self: {"display_name": self.auth_manager.get_access_token(as_dict=False), "id": "x"},
    )
    path = tmp_path / ".spotify_token_cache"
    path.write_text(
        json.dumps(
            {
                "access_token": "old",
                "refresh_token": "old-refresh",
                "expires_at": 0,
                "scope": " ".join(auth.SCOPES),
            }
        )
    )

    def use(refresh_error: str) -> _TokenEndpoint:
        endpoint = _TokenEndpoint(refresh_error)
        monkeypatch.setattr(requests.Session, "post", lambda _, url, **kw: endpoint.post(url, **kw))
        return endpoint

    return path, use


def test_auth_command_asks_again_when_the_saved_login_was_revoked(expired_login) -> None:
    path, use = expired_login
    endpoint = use("invalid_grant")

    result = CliRunner().invoke(cli.app, ["auth"])

    assert result.exit_code == 0, result.output
    assert "Authenticated as new" in result.output
    assert endpoint.grants == ["refresh_token", "authorization_code"]
    assert json.loads(path.read_text())["refresh_token"] == "new-refresh"


def test_login_keeps_other_oauth_errors_and_the_saved_file(expired_login) -> None:
    path, use = expired_login
    endpoint = use("invalid_client")

    with pytest.raises(SpotifyOauthError):
        auth.login()

    assert endpoint.grants == ["refresh_token"]
    assert json.loads(path.read_text())["refresh_token"] == "old-refresh"
