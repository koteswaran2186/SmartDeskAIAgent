"""Tool wrappers are tested with all remote services mocked."""
import json
from backend import tools


def test_jira_status_tool_owner_and_error_branches(monkeypatch):
    """ Verify the jira status tool owner and error branches behavior and its expected result. """
    tool = tools.build_jira_ticket_status_tool({"token": "x"}, "alice@example.com")
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: {"key": "SD-1", "employee_email": "ALICE@example.com"})
    assert tool.invoke({"issue_key": "SD-1"})["key"] == "SD-1"
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: {"key": "SD-1", "employee_email": "bob@example.com"})
    assert tool.invoke({"issue_key": "SD-1"}) == "No ticket found"
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(tools.JiraTicketNotFoundError()))
    assert tool.invoke({"issue_key": "SD-1"}) == "No ticket found"
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(ValueError("HTTP 403")))
    assert tool.invoke({"issue_key": "SD-1"}) == "No ticket found"
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(ValueError("bad data")))
    try:
        tool.invoke({"issue_key": "SD-1"})
    except ValueError as exc:
        assert str(exc) == "bad data"
    else:
        raise AssertionError("Unexpected ValueError suppression")


def test_knowledge_tool_limits_sources_and_names_domain(monkeypatch):
    """ Verify the knowledge tool limits sources and names domain behavior and its expected result. """
    monkeypatch.setattr(tools, "ask_knowledge_base", lambda _q, **_kwargs: {"answer": "ok", "sources": [{"i": i} for i in range(5)], "extra": True})
    tool = tools.build_knowledge_agent_tool("IT support")
    payload = json.loads(tool.invoke({"question": "vpn"}))
    assert tool.name == "search_it_knowledge"
    assert payload["retrieved_count"] == 3
    assert len(payload["sources"]) == 3
    fallback = tools.build_knowledge_agent_tool("")
    assert fallback.name == "search_hr_policy_knowledge"


def test_jira_agent_tools_optional_employee_listing(monkeypatch):
    """ Verify the jira agent tools optional employee listing behavior and its expected result. """
    monkeypatch.setattr(tools, "search_tickets_by_query", lambda *_a, **_kw: [{"key": "SD-1"}])
    monkeypatch.setattr(tools, "get_employee_tickets", lambda *_a, **_kw: [{"key": "SD-2"}])
    without_email = tools.build_jira_agent_tools({})
    assert len(without_email) == 2
    assert without_email[0].invoke({"query": "vpn"}) == "[{'key': 'SD-1'}]"
    with_email = tools.build_jira_agent_tools({}, "alice@example.com")
    assert len(with_email) == 3
    assert with_email[2].invoke({}) == "[{'key': 'SD-2'}]"
