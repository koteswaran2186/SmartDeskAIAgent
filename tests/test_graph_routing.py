"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

from backend.graph import route_by_intent


def test_pending_ticket_routes_to_confirmation(monkeypatch):
    """ Verify the pending ticket routes to confirmation behavior and its expected result. """
    monkeypatch.setattr("backend.graph._get_pending_ticket", lambda _cid: {"summary": "VPN"})
    assert route_by_intent({"conversation_id": "c1", "intent": "knowledge"}) == "confirmation"


def test_other_intent_is_blocked_from_orchestrator(monkeypatch):
    """ Verify the other intent is blocked from orchestrator behavior and its expected result. """
    monkeypatch.setattr("backend.graph._get_pending_ticket", lambda _cid: None)
    assert route_by_intent({"conversation_id": "c1", "intent": "other"}) == "other"


def test_supported_intent_routes_to_orchestrator(monkeypatch):
    """ Verify the supported intent routes to orchestrator behavior and its expected result. """
    monkeypatch.setattr("backend.graph._get_pending_ticket", lambda _cid: None)
    assert route_by_intent({"conversation_id": "c1", "intent": "knowledge"}) == "orchestrator"


def test_graph_keeps_router_and_orchestrator_but_not_orphan_ticket_node():
    """Router and orchestrator stay distinct; ticket preview remains a specialist helper."""
    from backend.graph import build_smartdesk_graph

    nodes = build_smartdesk_graph().get_graph().nodes
    assert "__start__" in nodes
    assert "orchestrator" in nodes
    assert "explicit_ticket" not in nodes
    assert "ticket_creation_agent" in nodes
