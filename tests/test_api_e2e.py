"""API-level browser-to-FastAPI contract tests with graph/Jira isolated at boundaries."""
import pytest
from fastapi.testclient import TestClient
from backend import main


@pytest.fixture
def client(monkeypatch):
    """ Implement the client operation used by this module. """
    monkeypatch.setattr(main.employee_auth, "require_employee", lambda _request: {
        "username": "alice", "email": "alice@example.com", "employee_id": "E-1"
    })
    monkeypatch.setattr(main.jira_auth, "get_session", lambda *_a: {"access_token": "fake"})
    monkeypatch.setattr(main, "initialize_memory_store", lambda: None)
    monkeypatch.setattr(main, "collection_count", lambda: 1)
    monkeypatch.setattr(main, "load_all_files", lambda: 0)
    return TestClient(main.app)


def test_chat_api_passes_authenticated_identity_to_graph(client, monkeypatch):
    """ Verify the chat api passes authenticated identity to graph behavior and its expected result. """
    captured = {}
    def fake_graph(**kwargs):
        """ Implement the fake graph operation used by this module. """
        captured.update(kwargs)
        return {"type": "multi_agent_response", "answer": "VPN steps"}
    monkeypatch.setattr(main, "run_smartdesk_graph", fake_graph)
    response = client.post("/chat", json={"message": "How do I request VPN access?", "conversation_id": "browser-chat-1"})
    assert response.status_code == 200
    assert response.json()["answer"] == "VPN steps"
    assert captured["employee_id"] == "E-1"
    assert captured["employee_email"] == "alice@example.com"
    assert captured["conversation_id"].startswith("employee:alice:")


def test_chat_api_returns_safe_service_error(client, monkeypatch):
    """ Verify the chat api returns safe service error behavior and its expected result. """
    def broken_graph(**_kwargs):
        """ Implement the broken graph operation used by this module. """
        raise RuntimeError("internal provider details")
    monkeypatch.setattr(main, "run_smartdesk_graph", broken_graph)
    response = client.post("/chat", json={"message": "How do I request VPN access?"})
    assert response.status_code == 503
    assert "internal provider details" not in response.text
