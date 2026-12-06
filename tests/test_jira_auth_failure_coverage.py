"""Additional Jira OAuth storage and refresh failure-path tests."""
import time
from types import SimpleNamespace
import pytest
from fastapi import HTTPException
from cryptography.fernet import Fernet
from backend import jira_auth as auth


def _request(cookie=None):
    """ Internal helper that supports the request operation. """
    headers = [(b"cookie", f"{auth.COOKIE_NAME}={cookie}".encode())] if cookie else []
    return auth.Request({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http", "path": "/", "raw_path": b"/", "query_string": b"", "headers": headers, "server": ("test", 80), "client": ("test", 1), "root_path": ""})


class Lock:
    """ Implement the Lock operation used by this module. """
    def __init__(self, acquired=True): self.acquired, self.released = acquired, False
    def acquire(self): return self.acquired
    def release(self): self.released = True


def test_start_login_rejects_empty_identity_and_revokes_wrong_owner(monkeypatch):
    """ Verify the start login rejects empty identity and revokes wrong owner behavior and its expected result. """
    monkeypatch.setattr(auth, "CLIENT_ID", "client")
    monkeypatch.setattr(auth, "CLIENT_SECRET", "secret")
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    with pytest.raises(HTTPException) as exc:
        auth.start_login(_request(), " ")
    assert exc.value.status_code == 401
    deleted = []
    monkeypatch.setattr(auth, "_load_session", lambda _sid: {"employee_identity": "bob@example.com"})
    monkeypatch.setattr(auth.session_store, "delete_jira_session", deleted.append)
    monkeypatch.setattr(auth.session_store, "ping", lambda: True)
    monkeypatch.setattr(auth.session_store, "set_jira_oauth_state", lambda *_a: None)
    result = auth.start_login(_request("old-sid"), "alice@example.com")
    assert deleted == ["old-sid"]
    assert auth.COOKIE_NAME in result.headers["set-cookie"]


def test_load_session_empty_and_redis_failure(monkeypatch):
    """ Verify the load session empty and redis failure behavior and its expected result. """
    monkeypatch.setattr(auth.session_store, "get_jira_session", lambda _sid: None)
    assert auth._load_session("sid") is None
    monkeypatch.setattr(auth.session_store, "get_jira_session", lambda _sid: (_ for _ in ()).throw(RuntimeError("redis")))
    with pytest.raises(HTTPException) as exc:
        auth._load_session("sid")
    assert exc.value.status_code == 503
    assert exc.value.headers["Retry-After"] == "3"


def test_refresh_waits_for_other_worker_and_returns_fresh_session(monkeypatch):
    """ Verify the refresh waits for other worker and returns fresh session behavior and its expected result. """
    lock = Lock(False)
    fresh = {"expires_at": time.time() + 600}
    monkeypatch.setattr(auth.session_store, "jira_refresh_lock", lambda _sid: lock)
    monkeypatch.setattr(auth, "_load_session", lambda _sid: fresh)
    assert auth._refresh_session("sid", {}) is fresh
    assert lock.released is False


def test_refresh_no_session_no_refresh_token_and_invalid_grant(monkeypatch):
    """ Verify the refresh no session no refresh token and invalid grant behavior and its expected result. """
    lock = Lock(True)
    monkeypatch.setattr(auth.session_store, "jira_refresh_lock", lambda _sid: lock)
    monkeypatch.setattr(auth, "_load_session", lambda _sid: None)
    assert auth._refresh_session("sid", {}) is None
    assert lock.released is True

    lock = Lock(True)
    deleted = []
    monkeypatch.setattr(auth.session_store, "jira_refresh_lock", lambda _sid: lock)
    monkeypatch.setattr(auth, "_load_session", lambda _sid: {"expires_at": 0})
    monkeypatch.setattr(auth.session_store, "delete_jira_session", deleted.append)
    assert auth._refresh_session("sid", {}) is None
    assert deleted == ["sid"]

    lock = Lock(True)
    monkeypatch.setattr(auth.session_store, "jira_refresh_lock", lambda _sid: lock)
    monkeypatch.setattr(auth, "_load_session", lambda _sid: {"expires_at": 0, "refresh_token": "old"})
    monkeypatch.setattr(auth, "requests", SimpleNamespace(post=lambda *_a, **_kw: SimpleNamespace(ok=False, status_code=400, text="invalid", json=lambda: {"error": "invalid_grant"})))
    deleted.clear()
    assert auth._refresh_session("sid", {}) is None
    assert deleted == ["sid"]
    assert lock.released is True
