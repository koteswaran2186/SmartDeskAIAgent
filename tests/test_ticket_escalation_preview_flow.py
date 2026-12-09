from __future__ import annotations

from backend import graph


def test_yes_please_is_recognized_as_escalation_approval():
    assert graph._is_affirmative_escalation_reply("yes please")
    assert graph._is_affirmative_escalation_reply("Yes, please!")
    assert graph._is_affirmative_escalation_reply("go ahead")
    assert not graph._is_affirmative_escalation_reply("maybe later")
    assert not graph._is_affirmative_escalation_reply("no")


def test_preview_cancellation_wins_over_stale_completed_ticket(monkeypatch):
    cleared = []
    completed = []
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: {"summary": "new issue"})
    monkeypatch.setattr(
        graph,
        "_get_completed_ticket",
        lambda _cid: {"type": "ticket_created", "ticket": {"key": "KAN-26"}},
    )
    monkeypatch.setattr(graph, "_clear_pending_ticket", lambda cid: cleared.append(cid))
    monkeypatch.setattr(
        graph,
        "_set_completed_ticket",
        lambda cid, response: completed.append((cid, response)),
    )

    result = graph._confirmation_agent({
        "conversation_id": "cancel-test",
        "confirm_ticket": False,
        "employee_email": None,
        "ticket_fields": None,
        "ticket_description_override": None,
        "jira_session": {"site_url": "https://example.atlassian.net"},
    })

    assert result["response"]["type"] == "ticket_cancelled"
    assert result["response"]["message"] == (
        "Ticket creation has been cancelled. No Jira ticket was created."
    )
    assert cleared == ["cancel-test"]
    assert completed and completed[0][1]["type"] == "ticket_cancelled"
