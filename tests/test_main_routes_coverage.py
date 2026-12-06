"""FastAPI endpoint branches with authentication and integrations isolated."""
import pytest
from fastapi.testclient import TestClient
from fastapi import HTTPException
from backend import main


@pytest.fixture
def api_client(monkeypatch):
    """ Implement the api client operation used by this module. """
    monkeypatch.setattr(main.employee_auth, "require_employee", lambda _r: {"username": "alice", "email": "alice@example.com", "employee_id": "E1"})
    monkeypatch.setattr(main.jira_auth, "get_session", lambda *_a: None)
    monkeypatch.setattr(main.jira_auth, "disconnect", lambda *_a: None)
    monkeypatch.setattr(main, "initialize_memory_store", lambda: None)
    monkeypatch.setattr(main, "collection_count", lambda: 4)
    monkeypatch.setattr(main, "load_all_files", lambda: 0)
    return TestClient(main.app)


def test_health_and_graph(api_client, monkeypatch):
    """ Verify the health and graph behavior and its expected result. """
    monkeypatch.setattr(main.session_store, "ping", lambda: True)
    monkeypatch.setattr(main, "tracing_status", lambda: {"enabled": False})
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["knowledge_collection_count"] == 4
    graph = api_client.get("/graph").json()
    assert graph["format"] == "mermaid"
    assert "Employee Query" in graph["diagram"]


def test_employee_login_success_invalid_limited_and_internal_error(api_client, monkeypatch):
    """ Verify the employee login success invalid limited and internal error behavior and its expected result. """
    monkeypatch.setattr(main.employee_auth, "login_is_rate_limited", lambda _u: False)
    monkeypatch.setattr(main.employee_auth, "authenticate", lambda *_a: {"username": "alice"})
    monkeypatch.setattr(main.employee_auth, "create_session", lambda _u: "token")
    monkeypatch.setattr(main.employee_auth, "set_session_cookie", lambda *_a: None)
    response = api_client.post("/api/auth/login", json={"username": "alice", "password": "pw"})
    assert response.status_code == 200 and response.json()["authenticated"] is True
    monkeypatch.setattr(main.employee_auth, "login_is_rate_limited", lambda _u: True)
    assert api_client.post("/api/auth/login", json={"username": "alice", "password": "pw"}).status_code == 429
    monkeypatch.setattr(main.employee_auth, "login_is_rate_limited", lambda _u: False)
    monkeypatch.setattr(main.employee_auth, "authenticate", lambda *_a: None)
    monkeypatch.setattr(main.employee_auth, "record_login_failure", lambda _u: None)
    assert api_client.post("/api/auth/login", json={"username": "alice", "password": "pw"}).status_code == 401
    monkeypatch.setattr(main.employee_auth, "authenticate", lambda *_a: (_ for _ in ()).throw(RuntimeError()))
    assert api_client.post("/api/auth/login", json={"username": "alice", "password": "pw"}).status_code == 503


def test_jira_status_and_callback_validation(api_client, monkeypatch):
    """ Verify the jira status and callback validation behavior and its expected result. """
    response = api_client.get("/api/jira/status")
    assert response.status_code == 200 and response.json()["connected"] is False
    monkeypatch.setattr(main.jira_auth, "get_session", lambda *_a: {"site_name": "Example", "site_url": "https://jira.example"})
    assert api_client.get("/api/jira/status").json()["site_name"] == "Example"
    assert api_client.get("/api/jira/callback?error=access_denied").status_code == 400
    assert api_client.get("/api/jira/callback").status_code == 400


def test_memory_endpoints_success_not_found_and_failure(api_client, monkeypatch):
    """ Verify the memory endpoints success not found and failure behavior and its expected result. """
    monkeypatch.setattr(main, "list_employee_memories", lambda _id: [{"id": 1}])
    assert api_client.get("/api/memory").json()["memories"] == [{"id": 1}]
    monkeypatch.setattr(main, "delete_employee_memory", lambda *_a: True)
    assert api_client.delete("/api/memory/1").json()["deleted"] is True
    monkeypatch.setattr(main, "delete_employee_memory", lambda *_a: False)
    assert api_client.delete("/api/memory/2").status_code == 404
    monkeypatch.setattr(main, "delete_employee_memory", lambda *_a: 3)
    assert api_client.delete("/api/memory").json()["count"] == 3
    monkeypatch.setattr(main, "list_employee_memories", lambda _id: (_ for _ in ()).throw(RuntimeError()))
    assert api_client.get("/api/memory").status_code == 503


def test_chat_maps_domain_errors_and_generic_error(api_client, monkeypatch):
    """ Verify the chat maps domain errors and generic error behavior and its expected result. """
    monkeypatch.setattr(main, "run_smartdesk_graph", lambda **_kw: {"answer": "ok"})
    response = api_client.post("/chat", json={"message": "hello"})
    assert response.status_code == 200 and response.json()["answer"] == "ok"
    for error, status in [(ValueError("bad"), 400), (PermissionError("denied"), 401), (TimeoutError(), 503), (RuntimeError(), 503)]:
        monkeypatch.setattr(main, "run_smartdesk_graph", lambda **_kw: (_ for _ in ()).throw(error))
        assert api_client.post("/chat", json={"message": "hello"}).status_code == status
