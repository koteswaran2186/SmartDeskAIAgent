from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import main


def test_lifespan_startup_success_and_failure(monkeypatch):
    monkeypatch.setattr(main, "initialize_memory_store", lambda: None)
    monkeypatch.setattr(main, "collection_count", lambda: 0)
    monkeypatch.setattr(main, "load_all_files", lambda: 0)
    with TestClient(main.app):
        pass

    monkeypatch.setattr(main, "initialize_memory_store", lambda: (_ for _ in ()).throw(RuntimeError("db")))
    monkeypatch.setattr(main, "collection_count", lambda: (_ for _ in ()).throw(RuntimeError("chroma")))
    with TestClient(main.app):
        pass


def test_health_login_callback_memory_and_chat_error_paths(monkeypatch):
    client = TestClient(main.app, raise_server_exceptions=False)

    monkeypatch.setattr(main.session_store, "ping", lambda: (_ for _ in ()).throw(RuntimeError("redis")))
    monkeypatch.setattr(main, "collection_count", lambda: (_ for _ in ()).throw(RuntimeError("chroma")))
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "degraded"

    monkeypatch.setattr(main.employee_auth, "login_is_rate_limited", lambda _u: True)
    assert client.post("/api/auth/login", json={"username": "a", "password": "b"}).status_code == 429

    monkeypatch.setattr(main.employee_auth, "login_is_rate_limited", lambda _u: False)
    monkeypatch.setattr(main.employee_auth, "authenticate", lambda _u, _p: None)
    monkeypatch.setattr(main.employee_auth, "record_login_failure", lambda _u: None)
    assert client.post("/api/auth/login", json={"username": "a", "password": "b"}).status_code == 401

    monkeypatch.setattr(main.employee_auth, "authenticate", lambda _u, _p: (_ for _ in ()).throw(RuntimeError("down")))
    assert client.post("/api/auth/login", json={"username": "a", "password": "b"}).status_code == 503

    monkeypatch.setattr(
        main.employee_auth,
        "require_employee",
        lambda _req: {"username": "alice", "email": "alice@example.com", "employee_id": "E1"},
    )
    assert client.get("/api/jira/callback?error=access_denied").status_code == 400
    assert client.get("/api/jira/callback").status_code == 400

    monkeypatch.setattr(main, "list_employee_memories", lambda _e: (_ for _ in ()).throw(RuntimeError("db")))
    assert client.get("/api/memory").status_code == 503

    monkeypatch.setattr(main, "delete_employee_memory", lambda *_a: 0)
    assert client.delete("/api/memory/99").status_code == 404

    monkeypatch.setattr(main, "delete_employee_memory", lambda *_a: (_ for _ in ()).throw(RuntimeError("db")))
    assert client.delete("/api/memory/99").status_code == 503
    assert client.delete("/api/memory").status_code == 503

    monkeypatch.setattr(main.jira_auth, "get_session", lambda *_a: None)
    for exc, expected in [
        (ValueError("bad"), 400),
        (PermissionError("denied"), 401),
        (TimeoutError("slow"), 503),
        (RuntimeError("boom"), 503),
    ]:
        monkeypatch.setattr(main, "run_smartdesk_graph", lambda *_a, _e=exc, **_kw: (_ for _ in ()).throw(_e))
        assert client.post("/chat", json={"message": "hi"}).status_code == expected

def test_auth_me_logout_and_jira_routes_success(monkeypatch):
    client = TestClient(main.app)
    emp = {"username": "alice", "email": "alice@example.com", "employee_id": "E1"}
    monkeypatch.setattr(main.employee_auth, "require_employee", lambda _req: emp)
    monkeypatch.setattr(main.employee_auth, "clear_session", lambda *_a: None)
    monkeypatch.setattr(main.jira_auth, "disconnect", lambda *_a: None)
    monkeypatch.setattr(main.jira_auth, "start_login", lambda *_a: {"ok": True})
    monkeypatch.setattr(main.jira_auth, "finish_login", lambda *_a: ("sid-1", {"id": "c1"}))
    monkeypatch.setattr(
        main.jira_auth,
        "get_session",
        lambda *_a: {"site_name": "Acme", "site_url": "https://atlassian.net"},
    )

    assert client.get("/api/auth/me").json()["employee"]["username"] == "alice"
    assert client.post("/api/auth/logout").json()["authenticated"] is False
    assert client.get("/api/jira/login").json() == {"ok": True}

    cb = client.get("/api/jira/callback?code=abc&state=xyz", follow_redirects=False)
    assert cb.status_code == 307
    assert main.jira_auth.COOKIE_NAME in cb.cookies

    st = client.get("/api/jira/status").json()
    assert st == {"connected": True, "site_name": "Acme", "site_url": "https://atlassian.net"}
    assert client.post("/api/jira/logout").json()["connected"] is False
