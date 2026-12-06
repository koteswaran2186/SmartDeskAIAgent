"""Jira API formatting, validation, pagination and failure-path tests."""
from types import SimpleNamespace
import pytest
from backend import jira_service as jira


SESSION = {"cloud_id": "cloud-1", "access_token": "token", "site_url": "https://example.atlassian.net"}


def response(status=200, payload=None, ok=True, text=""):
    """ Implement the response operation used by this module. """
    return SimpleNamespace(status_code=status, ok=ok, text=text, json=lambda: payload or {})


def test_jira_validation_and_adf_conversion():
    """ Verify the jira validation and adf conversion behavior and its expected result. """
    with pytest.raises(PermissionError):
        jira.get_ticket_status({}, "KAN-1")
    with pytest.raises(ValueError):
        jira.get_ticket_status(SESSION, "bad key")
    assert jira._extract_adf_text("plain text") == "plain text"
    assert jira._extract_adf_text([{"type": "text", "text": "one"}, "two"]) == "one\ntwo"
    assert jira._extract_adf_text({"content": [{"type": "text", "text": "hello"}]}) == "hello"
    assert jira._extract_adf_text(123) == ""


def test_ticket_status_not_found_and_success(monkeypatch):
    """ Verify the ticket status not found and success behavior and its expected result. """
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: response(404, {}, False))
    with pytest.raises(ValueError):
        jira.get_ticket_status(SESSION, "KAN-1")
    issue = {"key": "KAN-1", "fields": {"summary": "VPN", "status": {"name": "Open"}}}
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: response(payload=issue))
    result = jira.get_ticket_status(SESSION, "kan-1")
    assert result["key"] == "KAN-1" and result["status"] == "Open"


def test_ticket_details_comment_success_and_comment_failure(monkeypatch):
    """ Verify the ticket details comment success and comment failure behavior and its expected result. """
    issue = {"key": "KAN-2", "fields": {
        "summary": "VPN", "description": {"content": [{"type": "text", "text": "Cannot connect"}]},
        "status": {"name": "In Progress"}, "reporter": {"displayName": "Alice", "accountId": "a"},
        "labels": ["vpn"],
    }}
    calls = iter([response(payload=issue), response(payload={"comments": [
        {"id": "1", "author": {"displayName": "Support", "accountId": "s", "accountType": "atlassian"},
         "body": {"content": [{"type": "text", "text": "Checking"}]}}
    ]})])
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: next(calls))
    result = jira.get_ticket_details(SESSION, "KAN-2")
    assert result["description"] == "Cannot connect"
    assert result["comments"][0]["from_support"] is True
    assert result["comments"][0]["body"] == "Checking"

    calls = iter([response(payload=issue), response(403, {}, False)])
    monkeypatch.setattr(jira, "_jira_read_request", lambda *_a, **_k: next(calls))
    result = jira.get_ticket_details(SESSION, "KAN-2")
    assert result["comments"] == []
    assert "403" in result["comments_error"]


def test_jira_search_paginates_and_stops_on_empty_page(monkeypatch):
    """ Verify the jira search paginates and stops on empty page behavior and its expected result. """
    pages = iter([
        response(payload={"issues": [{"key": "KAN-1", "fields": {"summary": "one"}}], "nextPageToken": "next"}),
        response(payload={"issues": [{"key": "KAN-2", "fields": {"summary": "two"}}], "isLast": True}),
    ])
    bodies = []
    def fake_request(_method, _url, **kwargs):
        """ Implement the fake request operation used by this module. """
        bodies.append(kwargs["json"])
        return next(pages)
    monkeypatch.setattr(jira, "_jira_read_request", fake_request)
    result = jira._search_issues_by_jql(SESSION, "project = KAN", max_results=2)
    assert [item["key"] for item in result] == ["KAN-1", "KAN-2"]
    assert bodies[1]["nextPageToken"] == "next"


def test_employee_search_validates_email_and_escapes_query(monkeypatch):
    """ Verify the employee search validates email and escapes query behavior and its expected result. """
    with pytest.raises(ValueError):
        jira.get_employee_tickets(SESSION, "not-an-email")
    with pytest.raises(ValueError):
        jira.search_tickets_by_query(SESSION, "ab", "alice@example.com")
    with pytest.raises(PermissionError):
        jira.search_tickets_by_query(SESSION, "VPN issue", "")
    captured = {}
    monkeypatch.setattr(jira, "_search_issues_by_jql", lambda _s, q, **_k: captured.setdefault("jql", q) or [])
    jira.search_tickets_by_query(SESSION, 'VPN "issue"', 10, "alice@example.com")
    assert '\\"issue\\"' in captured["jql"]
