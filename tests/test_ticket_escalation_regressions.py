"""Regression tests for escalation consent and ticket-preview cancellation."""
from backend import graph


def test_synthesizer_offers_escalation_for_no_documents(monkeypatch):
    stored = {}

    def update(_conversation_id, callback):
        stored.update(callback(dict(stored)))

    monkeypatch.setattr(graph.session_store, "update", update)
    result = graph.synthesizer_node({
        "conversation_id": "conversation-1",
        "message": "How do I access the payroll portal?",
        "agent_results": [{
            "agent": "hr_policy_agent",
            "retrieval_status": "no_retrieved_documents",
            "answer": "No matching policy found.",
            "sources": [],
        }],
    })

    assert result["response"]["type"] == "escalation"
    assert result["response"]["requires_consent"] is True
    assert stored["pending_escalation"]["original_query"] == "How do I access the payroll portal?"


def test_synthesizer_offers_escalation_below_confidence_threshold(monkeypatch):
    monkeypatch.setattr(graph.session_store, "update", lambda _cid, fn: fn({}))
    result = graph.synthesizer_node({
        "conversation_id": "conversation-2",
        "message": "What is the device replacement policy?",
        "agent_results": [{
            "agent": "it_support_agent",
            "retrieval_status": "below_confidence_threshold",
            "answer": "Insufficient evidence.",
            "sources": [],
        }],
    })
    assert result["response"]["type"] == "escalation"
    assert result["response"]["requires_consent"] is True


def test_preview_rejection_clears_stale_ticket_result_before_returning(monkeypatch):
    cleared = []
    completed = []
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: {"summary": "new issue"})
    monkeypatch.setattr(
        graph, "_get_completed_ticket",
        lambda _cid: {"type": "ticket_created", "ticket": {"key": "KAN-26"}},
    )
    monkeypatch.setattr(graph, "_clear_ticket_workflow", lambda cid: cleared.append(cid))
    monkeypatch.setattr(graph, "_set_completed_ticket", lambda cid, response: completed.append((cid, response)))

    result = graph._confirmation_agent({
        "conversation_id": "cancel-test",
        "confirm_ticket": False,
        "employee_email": None,
        "ticket_fields": None,
        "ticket_description_override": None,
        "jira_session": {"site_url": "https://example.atlassian.net"},
    })

    assert result["response"]["type"] == "ticket_cancelled"
    assert result["response"]["message"] == "Ticket creation has been cancelled. No Jira ticket was created."
    assert cleared == ["cancel-test"]
    assert completed and completed[0][1]["type"] == "ticket_cancelled"


def test_text_no_cancels_pending_preview_without_graph_or_jira(monkeypatch):
    cleared = []
    monkeypatch.setattr(graph, "_remember_turn", lambda *_args, **_kwargs: {"employee_email": None})
    monkeypatch.setattr(graph.context_manager, "prompt_context", lambda *_args: {})
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: {"summary": "VPN issue"})
    monkeypatch.setattr(graph, "_clear_ticket_workflow", lambda cid: cleared.append(cid))
    monkeypatch.setattr(graph, "_remember_assistant_response", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(graph.smartdesk_graph, "invoke", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("graph must not run")))

    result = graph._run_smartdesk_graph_impl(
        conversation_id="cancel-text-test",
        message="No, cancel",
        intent="knowledge",
    )

    assert result["type"] == "ticket_cancelled"
    assert result["message"] == "Ticket creation has been cancelled. No Jira ticket was created."
    assert cleared == ["cancel-text-test"]
