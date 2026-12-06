"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

from types import SimpleNamespace
import pytest
from backend import jira_service
from backend.tools import build_jira_ticket_status_tool


@pytest.mark.parametrize("status", [403, 404])
def test_ticket_missing_or_inaccessible_is_same_error(monkeypatch, status):
    """ Verify the ticket missing or inaccessible is same error behavior and its expected result. """
    response = SimpleNamespace(status_code=status, ok=False, text="hidden")
    monkeypatch.setattr(jira_service, "_jira_read_request", lambda *a, **k: response)
    with pytest.raises(jira_service.JiraTicketNotFoundError):
        jira_service.get_ticket_details({"cloud_id": "cloud", "access_token": "token"}, "KAN-45")


def test_status_tool_returns_no_ticket_found_for_403_404(monkeypatch):
    """ Verify the status tool returns no ticket found for 403 404 behavior and its expected result. """
    monkeypatch.setattr(jira_service, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(jira_service.JiraTicketNotFoundError()))
    tool = build_jira_ticket_status_tool({"access_token": "x"}, "alice@example.com")
    assert tool.invoke({"issue_key": "KAN-45"}) == "No ticket found"


def test_status_tool_hides_other_employee_ticket(monkeypatch):
    """ Verify the status tool hides other employee ticket behavior and its expected result. """
    monkeypatch.setattr(jira_service, "get_ticket_details", lambda *_a: {"key": "KAN-45", "employee_email": "bob@example.com"})
    tool = build_jira_ticket_status_tool({"access_token": "x"}, "alice@example.com")
    assert tool.invoke({"issue_key": "KAN-45"}) == "No ticket found"


def test_ticket_creation_posts_once_and_returns_key(monkeypatch):
    """ Verify the ticket creation posts once and returns key behavior and its expected result. """
    monkeypatch.setenv("JIRA_PROJECT_KEY", "KAN")
    monkeypatch.setattr(jira_service, "_employee_email_field", lambda: "customfield_10044")
    monkeypatch.setattr(jira_service, "_resolve_issue_type", lambda *_a: {"id": "10001"})
    calls = {"n": 0}
    def fake_post(*_a, **_k):
        """ Implement the fake post operation used by this module. """
        calls["n"] += 1
        return SimpleNamespace(ok=True, json=lambda: {"id": "1", "key": "KAN-46"})
    monkeypatch.setattr(jira_service.requests, "post", fake_post)
    result = jira_service.create_ticket(
        {"cloud_id": "cloud", "access_token": "token", "site_url": "https://example.atlassian.net"},
        summary="VPN issue", description="VPN fails", employee_email="alice@example.com",
    )
    assert result["key"] == "KAN-46"
    assert calls["n"] == 1
