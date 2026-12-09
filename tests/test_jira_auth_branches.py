from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
import requests
from cryptography.fernet import Fernet
from fastapi import HTTPException

from backend import jira_auth


def _req(cookies: dict | None = None):
    return SimpleNamespace(cookies=cookies or {})


class _FakeResponse:
    def __init__(self, ok: bool, status_code: int, payload, text: str = ""):
        self.ok = ok
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_start_login_revokes_other_employee_cookie(monkeypatch):
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", key)
    monkeypatch.setattr(jira_auth, "CLIENT_ID", "cid")
    monkeypatch.setattr(jira_auth, "CLIENT_SECRET", "csec")

    deleted, saved = [], []
    monkeypatch.setattr(jira_auth, "_load_session", lambda _sid: {"employee_identity": "other"})
    monkeypatch.setattr(jira_auth.session_store, "delete_jira_session", lambda sid: deleted.append(sid))
    monkeypatch.setattr(jira_auth.session_store, "ping", lambda: True)
    monkeypatch.setattr(jira_auth.session_store, "set_jira_oauth_state", lambda st, val, ttl: saved.append((st, val)))

    resp = jira_auth.start_login(_req({jira_auth.COOKIE_NAME: "old-sid"}), "alice")
    assert resp.status_code == 302
    assert deleted == ["old-sid"]
    assert saved[0][1]["sid"] != "old-sid"


def test_finish_login_token_and_resource_errors(monkeypatch):
    monkeypatch.setattr(jira_auth.session_store, "consume_jira_oauth_state", lambda _s: {
        "sid": "sid-1",
        "employee_identity": "alice",
        "created_at": time.time(),
    })

    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: (_ for _ in ()).throw(requests.RequestException("net")),
    )
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502

    monkeypatch.setattr(jira_auth.requests, "post", lambda *_a, **_kw: _FakeResponse(True, 200, {"access_token": "a"}))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502

    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: _FakeResponse(True, 200, {"access_token": "a", "refresh_token": "r"}),
    )
    monkeypatch.setattr(
        jira_auth.requests,
        "get",
        lambda *_a, **_kw: (_ for _ in ()).throw(requests.RequestException("down")),
    )
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502

    monkeypatch.setattr(jira_auth.requests, "get", lambda *_a, **_kw: _FakeResponse(True, 200, [{"name": "NoId"}]))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502


def test_refresh_session_paths_and_disconnect_guards(monkeypatch):
    key = Fernet.generate_key().decode()
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", key)

    busy_lock = SimpleNamespace(acquire=lambda: False, release=lambda: None)
    monkeypatch.setattr(jira_auth.session_store, "jira_refresh_lock", lambda _sid: busy_lock)
    monkeypatch.setattr(jira_auth, "_load_session", lambda _sid: {"expires_at": time.time() + 300})
    assert jira_auth._refresh_session("s1", {})["expires_at"] > time.time()

    monkeypatch.setattr(jira_auth, "_load_session", lambda _sid: {"expires_at": 0})
    with pytest.raises(HTTPException) as exc:
        jira_auth._refresh_session("s1", {})
    assert exc.value.status_code == 503

    lock = SimpleNamespace(acquire=lambda: True, release=lambda: None)
    monkeypatch.setattr(jira_auth.session_store, "jira_refresh_lock", lambda _sid: lock)
    monkeypatch.setattr(jira_auth, "_load_session", lambda _sid: {"expires_at": 0, "refresh_token": "rt"})
    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: _FakeResponse(False, 400, {"error": "invalid_grant"}),
    )
    deleted = []
    monkeypatch.setattr(jira_auth.session_store, "delete_jira_session", lambda sid: deleted.append(sid))
    assert jira_auth._refresh_session("s1", {}) is None
    assert deleted == ["s1"]

    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: _FakeResponse(True, 200, {"access_token": "new-a", "refresh_token": "new-r", "expires_in": 3600}),
    )
    saved = []
    monkeypatch.setattr(jira_auth.session_store, "set_jira_session", lambda sid, val, ttl: saved.append(sid))
    refreshed = jira_auth._refresh_session("s1", {})
    assert refreshed["access_token"] == "new-a"
    assert saved == ["s1"]

    with pytest.raises(HTTPException) as exc:
        jira_auth.disconnect(_req({jira_auth.COOKIE_NAME: "s1"}), "")
    assert exc.value.status_code == 401

    monkeypatch.setattr(jira_auth, "_load_session", lambda _sid: {"employee_identity": "bob"})
    with pytest.raises(HTTPException) as exc:
        jira_auth.disconnect(_req({jira_auth.COOKIE_NAME: "s1"}), "alice")
    assert exc.value.status_code == 403

def test_start_login_redis_error_and_finish_login_edge_errors(monkeypatch):
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(jira_auth, "CLIENT_ID", "cid")
    monkeypatch.setattr(jira_auth, "CLIENT_SECRET", "csec")
    monkeypatch.setattr(jira_auth.session_store, "ping", lambda: (_ for _ in ()).throw(RuntimeError("redis")))

    with pytest.raises(HTTPException) as exc:
        jira_auth.start_login(_req(), "alice")
    assert exc.value.status_code == 503

    monkeypatch.setattr(jira_auth.session_store, "consume_jira_oauth_state", lambda _s: (_ for _ in ()).throw(RuntimeError("redis")))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req(), "alice")
    assert exc.value.status_code == 503

    monkeypatch.setattr(jira_auth.session_store, "consume_jira_oauth_state", lambda _s: {
        "sid": "sid-1",
        "employee_identity": "alice",
        "created_at": time.time(),
    })
    monkeypatch.setattr(jira_auth.requests, "post", lambda *_a, **_kw: _FakeResponse(False, 400, {}, text="bad"))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502

    monkeypatch.setattr(jira_auth.requests, "post", lambda *_a, **_kw: _FakeResponse(True, 200, {}))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 502

    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: _FakeResponse(True, 200, {"access_token": "a", "refresh_token": "r"}),
    )
    monkeypatch.setattr(jira_auth.requests, "get", lambda *_a, **_kw: _FakeResponse(True, 200, []))
    with pytest.raises(HTTPException) as exc:
        jira_auth.finish_login("code", "st", _req({jira_auth.COOKIE_NAME: "sid-1"}), "alice")
    assert exc.value.status_code == 403


def test_refresh_failures_and_disconnect_redis_error(monkeypatch):
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())
    monkeypatch.setattr(jira_auth.session_store, "jira_refresh_lock", lambda _s: (_ for _ in ()).throw(RuntimeError("redis")))
    with pytest.raises(HTTPException) as exc:
        jira_auth._refresh_session("s1", {})
    assert exc.value.status_code == 503

    lock = SimpleNamespace(
        acquire=lambda: True,
        release=lambda: (_ for _ in ()).throw(RuntimeError("expired")),
    )
    monkeypatch.setattr(jira_auth.session_store, "jira_refresh_lock", lambda _s: lock)
    monkeypatch.setattr(jira_auth, "_load_session", lambda _s: {"expires_at": 0, "refresh_token": "rt"})

    monkeypatch.setattr(
        jira_auth.requests,
        "post",
        lambda *_a, **_kw: (_ for _ in ()).throw(requests.RequestException("net")),
    )
    with pytest.raises(HTTPException) as exc:
        jira_auth._refresh_session("s1", {})
    assert exc.value.status_code == 503

    monkeypatch.setattr(jira_auth.requests, "post", lambda *_a, **_kw: _FakeResponse(False, 500, ValueError("no json"), text="err"))
    with pytest.raises(HTTPException) as exc:
        jira_auth._refresh_session("s1", {})
    assert exc.value.status_code == 503

    monkeypatch.setattr(jira_auth.requests, "post", lambda *_a, **_kw: _FakeResponse(True, 200, {}))
    with pytest.raises(HTTPException) as exc:
        jira_auth._refresh_session("s1", {})
    assert exc.value.status_code == 502

    monkeypatch.setattr(jira_auth, "_load_session", lambda _s: (_ for _ in ()).throw(RuntimeError("redis")))
    with pytest.raises(HTTPException) as exc:
        jira_auth.disconnect(_req({jira_auth.COOKIE_NAME: "s1"}), "alice")
    assert exc.value.status_code == 503
