from __future__ import annotations

from types import SimpleNamespace

import pytest
import requests

from backend import jira_service as js


class _Resp:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


def test_jira_read_request_transient_and_headers(monkeypatch):
    calls = iter([_Resp(503, text="busy"), _Resp(200, {"ok": True})])
    monkeypatch.setattr(js.requests, "request", lambda *_a, **_kw: next(calls))
    monkeypatch.setattr(js, "retry_call", lambda fn, **_kw: _attempt_twice(fn))

    resp = js._jira_read_request("GET", "https://example.test")
    assert resp.status_code == 200

    with pytest.raises(PermissionError):
        js._jira_headers({})


def _attempt_twice(fn):
    try:
        return fn()
    except requests.HTTPError:
        return fn()


def test_create_ticket_http_5xx_and_4xx(monkeypatch):
    session = {"cloud_id": "c1", "access_token": "tok", "site_url": "https://atlassian.net"}
    monkeypatch.setenv("JIRA_PROJECT_KEY", "SD")
    monkeypatch.setattr(js, "_resolve_issue_type", lambda *_a: {"id": "10", "name": "Task"})

    monkeypatch.setattr(js.requests, "post", lambda *_a, **_kw: _Resp(502, text="bad gateway"))
    with pytest.raises(RuntimeError, match="may already have been created"):
        js.create_ticket(session, summary="VPN", description="Broken", employee_email="a@b.com")

    monkeypatch.setattr(js.requests, "post", lambda *_a, **_kw: _Resp(400, text="bad field"))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        js.create_ticket(session, summary="VPN", description="Broken", employee_email="a@b.com")


def test_ticket_status_details_and_search_guards(monkeypatch):
    session = {"cloud_id": "c1", "access_token": "tok", "site_url": "https://atlassian.net"}

    monkeypatch.setattr(js, "_jira_read_request", lambda *_a, **_kw: _Resp(404))
    with pytest.raises(ValueError, match="was not found"):
        js.get_ticket_status(session, "SD-1")

    monkeypatch.setattr(js, "_jira_read_request", lambda *_a, **_kw: _Resp(400, text="bad"))
    with pytest.raises(RuntimeError, match="status lookup failed"):
        js.get_ticket_status(session, "SD-1")

    monkeypatch.setattr(js, "_jira_read_request", lambda *_a, **_kw: _Resp(403))
    with pytest.raises(js.JiraTicketNotFoundError):
        js.get_ticket_details(session, "SD-1")

    monkeypatch.setattr(js, "_jira_read_request", lambda *_a, **_kw: _Resp(400, text="err"))
    with pytest.raises(RuntimeError, match="ticket retrieval failed"):
        js.get_ticket_details(session, "SD-1")

    replies = iter([
        _Resp(200, {"id": "1", "key": "SD-1", "fields": {"summary": "VPN", "status": {"name": "Open"}}}),
        _Resp(500, text="comments down"),
    ])
    monkeypatch.setattr(js, "_jira_read_request", lambda *_a, **_kw: next(replies))
    details = js.get_ticket_details(session, "SD-1")
    assert details["comments"] == []
    assert "HTTP 500" in details["comments_error"]

    with pytest.raises(ValueError, match="at least three characters"):
        js.search_tickets_by_query(session, "ab", employee_email="a@b.com")

    with pytest.raises(PermissionError):
        js.search_tickets_by_query(session, "vpn issue", employee_email="invalid")
