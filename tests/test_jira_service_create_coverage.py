"""Additional Jira create/format/read-request branch coverage."""
from types import SimpleNamespace
import pytest
import requests
from backend import jira_service as jira

SESSION = {"cloud_id": "cloud-1", "access_token": "token", "site_url": "https://example.atlassian.net/"}


def test_email_field_validation_and_headers(monkeypatch):
    """ Verify the email field validation and headers behavior and its expected result. """
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "customfield_123")
    assert jira._employee_email_field() == "customfield_123"
    assert jira._employee_email_jql_field() == "cf[123]"
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "email")
    with pytest.raises(RuntimeError):
        jira._employee_email_field()
    with pytest.raises(PermissionError):
        jira._jira_headers({})
    assert jira._jira_headers(SESSION)["Authorization"] == "Bearer token"


def test_resolve_issue_type_configured_id_and_name(monkeypatch):
    """ Verify the resolve issue type configured id and name behavior and its expected result. """
    monkeypatch.delenv("JIRA_ISSUE_TYPE_ID", raising=False)
    monkeypatch.setenv("JIRA_ISSUE_TYPE_NAME", "task")
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: SimpleNamespace(ok=True, json=lambda: {"issueTypes": [{"id": "3", "name": "Task"}]}))
    assert jira._resolve_issue_type(SESSION, "SD") == {"id": "3", "name": "Task"}
    monkeypatch.setenv("JIRA_ISSUE_TYPE_ID", "3")
    assert jira._resolve_issue_type(SESSION, "SD")["id"] == "3"
    monkeypatch.setenv("JIRA_ISSUE_TYPE_ID", "99")
    with pytest.raises(RuntimeError, match="not available"):
        jira._resolve_issue_type(SESSION, "SD")
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: SimpleNamespace(ok=True, json=lambda: {"issueTypes": []}))
    monkeypatch.delenv("JIRA_ISSUE_TYPE_ID", raising=False)
    with pytest.raises(RuntimeError, match="no creatable"):
        jira._resolve_issue_type(SESSION, "SD")


def test_create_ticket_validation_and_success(monkeypatch):
    """ Verify the create ticket validation and success behavior and its expected result. """
    with pytest.raises(PermissionError):
        jira.create_ticket({}, summary="x", description="y", employee_email="a@b.com")
    with pytest.raises(ValueError):
        jira.create_ticket(SESSION, summary="", description="y", employee_email="a@b.com")
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "customfield_10044")
    monkeypatch.setenv("JIRA_PROJECT_KEY", "SD")
    monkeypatch.setattr(jira, "_resolve_issue_type", lambda *_a: {"id": "10001", "name": "Task"})
    captured = {}
    monkeypatch.setattr(jira, "requests", SimpleNamespace(post=lambda *_a, **kw: captured.update(kw) or SimpleNamespace(ok=True, json=lambda: {"id": "1", "key": "SD-1"})))
    result = jira.create_ticket(SESSION, summary=" VPN ", description=" Cannot connect ", employee_email="ALICE@example.com", employee_id="E1", labels=["needs review", "", "vpn"])
    assert result["key"] == "SD-1"
    fields = captured["json"]["fields"]
    assert fields["summary"] == "VPN"
    assert fields["labels"] == ["needs-review", "vpn"]
    assert fields["customfield_10044"] == "alice@example.com"


def test_create_ticket_project_priority_and_remote_failures(monkeypatch):
    """ Verify the create ticket project priority and remote failures behavior and its expected result. """
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "customfield_10044")
    with pytest.raises(ValueError, match="valid employee email"):
        jira.create_ticket(SESSION, summary="x", description="y", employee_email="bad")
    with pytest.raises(ValueError, match="Unsupported priority"):
        jira.create_ticket(SESSION, summary="x", description="y", employee_email="a@b.com", priority="Urgent")
    monkeypatch.delenv("JIRA_PROJECT_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JIRA_PROJECT_KEY"):
        jira.create_ticket(SESSION, summary="x", description="y", employee_email="a@b.com")
    monkeypatch.setenv("JIRA_PROJECT_KEY", "SD")
    monkeypatch.setattr(jira, "_resolve_issue_type", lambda *_a: {"id": "1", "name": "Task"})
    
    def raise_timeout(*args, **kwargs):
        """ Implement the raise timeout operation used by this module. """
        raise requests.Timeout("Jira request timed out")
    monkeypatch.setattr(jira.requests, "post", raise_timeout)
    with pytest.raises(RuntimeError, match="may already have been created"):
        jira.create_ticket(SESSION, summary="x", description="y", employee_email="a@b.com")


def test_format_issue_handles_missing_fields(monkeypatch):
    """ Verify the format issue handles missing fields behavior and its expected result. """
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "customfield_10044")
    result = jira._format_issue({"key": "SD-3", "fields": {}}, "https://jira.example/")
    assert result["status"] == "Unknown"
    assert result["assignee"] is None
    assert result["url"] == "https://jira.example/browse/SD-3"


def test_critical_priority_maps_to_jira_highest(monkeypatch):
    """Critical is the UI term; Jira receives its standard Highest priority."""
    monkeypatch.setenv("JIRA_EMAIL_FIELD", "customfield_10044")
    monkeypatch.setenv("JIRA_PROJECT_KEY", "SD")
    monkeypatch.setattr(jira, "_resolve_issue_type", lambda *_a: {"id": "1", "name": "Task"})
    captured = {}
    monkeypatch.setattr(
        jira.requests,
        "post",
        lambda *_a, **kw: captured.update(kw) or SimpleNamespace(ok=True, json=lambda: {"id": "2", "key": "SD-2"}),
    )
    jira.create_ticket(SESSION, summary="Urgent access issue", description="Access blocked", employee_email="employee@example.com", priority="Critical")
    assert captured["json"]["fields"]["priority"] == {"name": "Highest"}
