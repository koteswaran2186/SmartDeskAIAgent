"""Unit coverage for graph formatting, short-term memory and safety helpers."""
from backend import graph


def test_sanitize_generated_answer_removes_internal_links_and_reduces_whitespace():
    """ Verify the sanitize generated answer removes internal links and reduces whitespace behavior and its expected result. """
    value = "Open the ticket and link: https://jira.example/SD-1.\n\n\nTicket records from data.json are shown."
    result = graph._sanitize_generated_answer(value)
    assert "https://" not in result
    assert "ticket records" not in result.lower()
    assert "\n\n\n" not in result
    assert graph._sanitize_generated_answer(None) == ""


def test_transcript_and_user_context_filter_empty_and_bound_size():
    """ Verify the transcript and user context filter empty and bound size behavior and its expected result. """
    history = [
        {"role": "user", "content": "  Need VPN  "},
        {"role": "assistant", "content": "Use portal"},
        {"role": "memory", "content": "Remembered fact"},
        {"role": "unknown", "content": "context"},
        {"role": "user", "content": ""},
    ]
    transcript = graph._conversation_transcript(history)
    assert "Employee: Need VPN" in transcript
    assert "SmartDesk: Use portal" in transcript
    assert "Long-term memory: Remembered fact" in transcript
    assert graph._conversation_transcript(history, max_chars=10) == transcript[-10:]
    context = graph._conversation_user_context(history, "latest question")
    assert "- Need VPN" in context and "- latest question" in context
    assert graph._conversation_user_context([], "") == ""


def test_short_term_cache_requires_adjacent_user_assistant_pair():
    """ Verify the short term cache requires adjacent user assistant pair behavior and its expected result. """
    history = [
        {"role": "user", "content": "VPN access?"},
        {"role": "assistant", "content": "Use portal."},
        {"role": "user", "content": "Other question"},
    ]
    assert graph._retrieve_short_term_cached_answer(history, "VPN access!") == "Use portal."
    assert graph._retrieve_short_term_cached_answer(history, "missing") is None
    assert graph._retrieve_short_term_cached_answer([], "  ") is None


def test_preview_payload_defaults_and_remember_ticket_key(monkeypatch):
    """ Verify the preview payload defaults and remember ticket key behavior and its expected result. """
    payload = graph._preview_payload("c1", {"summary": "VPN", "description": "Help"})
    assert payload["ticket_preview"]["category"] == "General"
    assert payload["ticket_preview"]["priority"] == "Medium"
    assert payload["ticket_preview"]["labels"] == []
    captured = {}
    monkeypatch.setattr(graph.session_store, "update", lambda cid, fn: captured.update(cid=cid, value=fn({})))
    graph._remember_ticket_key("c1", None)
    assert captured == {}
    graph._remember_ticket_key("c1", "SD-1")
    assert captured["value"]["last_ticket_key"] == "SD-1"


def test_route_by_intent_confirmation_and_other(monkeypatch):
    """ Verify the route by intent confirmation and other behavior and its expected result. """
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: {"summary": "VPN"})
    assert graph.route_by_intent({"conversation_id": "c1", "intent": "other"}) == "confirmation"
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: None)
    assert graph.route_by_intent({"conversation_id": "c1", "intent": "other"}) == "other"
    assert graph.route_by_intent({"conversation_id": "c1", "intent": "knowledge"}) == "orchestrator"


def test_remember_turn_identity_dedup_and_context(monkeypatch):
    """ Verify the remember turn identity dedup and context behavior and its expected result. """
    store = {"messages": [{"role": "user", "content": "old"}], "employee_email": "A@EXAMPLE.COM"}
    monkeypatch.setattr(graph.session_store, "update", lambda _cid, fn: fn(store))
    first = graph._remember_turn("c1", "user", "Please help with VPN", ticket_fields={"employee_email": "ALICE@example.com"})
    assert first["employee_email"] == "alice@example.com"
    count = len(store["messages"])
    graph._remember_turn("c1", "user", "Please help with VPN", ticket_fields={"employee_email": "ALICE@example.com"})
    assert len(store["messages"]) == count
    graph._remember_turn("c1", "user", "hello")
    assert "Please help with VPN" in store["active_issue_context"]


def test_remember_assistant_response_persists_supported_types(monkeypatch):
    """ Verify the remember assistant response persists supported types behavior and its expected result. """
    turns, answers = [], []
    monkeypatch.setattr(graph, "_remember_turn", lambda *args: turns.append(args))
    monkeypatch.setattr(graph, "remember_employee_turn", lambda *args: None)
    monkeypatch.setattr(graph, "remember_employee_query_answer", lambda *args: answers.append(args))
    graph._remember_assistant_response("c1", {"type": "multi_agent_response", "answer": "Answer"}, "E1", "Question")
    assert turns and answers
    turns.clear()
    graph._remember_assistant_response("c1", {"type": "ticket_created", "ticket": {"key": "SD-1", "summary": "VPN"}}, "E1")
    assert "Created Jira ticket SD-1" in turns[0][2]
    before = len(turns)
    graph._remember_assistant_response("c1", "not a dict", "E1")
    assert len(turns) == before


def test_find_duplicate_ticket_exact_and_unverified_llm_key(monkeypatch):
    """ Verify the find duplicate ticket exact and unverified llm key behavior and its expected result. """
    monkeypatch.setattr(graph, "get_employee_tickets", lambda *_a, **_kw: [{"key": "SD-1", "summary": "VPN access issue"}])
    exact = graph._find_duplicate_ticket({}, {"employee_email": "a@b.com", "summary": "vpn-access issue"})
    assert exact["key"] == "SD-1"
    monkeypatch.setattr(graph, "duplicate_check_chain", type("Chain", (), {"invoke": lambda self, _p: type("Decision", (), {"is_duplicate": True, "matching_ticket_key": "SD-999", "reason": "similar"})()})())
    result = graph._find_duplicate_ticket({}, {"employee_email": "a@b.com", "summary": "VPN", "description": "help"})
    assert result is None
    monkeypatch.setattr(graph, "get_employee_tickets", lambda *_a, **_kw: [])
    assert graph._find_duplicate_ticket({}, {"employee_email": "a@b.com", "summary": "VPN"}) is None
