"""Tests for bounded supervisor-mediated specialist collaboration."""

from types import SimpleNamespace

from backend import graph


def _state(**overrides):
    state = {
        "conversation_id": "collab-test",
        "message": "I cannot access VPN after joining; explain onboarding access too.",
        "employee_email": "employee@example.com",
        "jira_session": None,
        "conversation_history": [],
        "agent_results": [
            {
                "agent": "it_support_agent",
                "task": "Troubleshoot VPN access",
                "answer": "VPN access troubleshooting findings",
                "sources": [],
            }
        ],
        "collaboration_round": 0,
    }
    state.update(overrides)
    return state


def test_supervisor_delegates_to_new_relevant_specialist(monkeypatch):
    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(
            invoke=lambda _payload: SimpleNamespace(
                action="delegate",
                agent="hr_policy_agent",
                task="Retrieve onboarding access steps relevant to the employee's VPN access request.",
            )
        ),
    )

    result = graph.collaboration_supervisor_node(_state())

    assert result.update == {"collaboration_round": 1}
    assert len(result.goto) == 1
    assert result.goto[0].node == "hr_policy_agent"
    assert "onboarding access" in result.goto[0].arg["task_description"]


def test_supervisor_does_not_repeat_agent(monkeypatch):
    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(
            invoke=lambda _payload: SimpleNamespace(
                action="delegate",
                agent="it_support_agent",
                task="Repeat VPN lookup",
            )
        ),
    )
    result = graph.collaboration_supervisor_node(_state())
    assert result.goto == "synthesizer"


def test_supervisor_respects_maximum_rounds(monkeypatch):
    called = []
    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(invoke=lambda _payload: called.append(True)),
    )
    monkeypatch.setattr(graph, "_MAX_COLLABORATION_ROUNDS", 1)
    result = graph.collaboration_supervisor_node(_state(collaboration_round=1))
    assert result.goto == "synthesizer"
    assert called == []


def test_supervisor_synthesizes_when_decision_is_synthesize(monkeypatch):
    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(
            invoke=lambda _payload: SimpleNamespace(
                action="synthesize", agent=None, task=""
            )
        ),
    )
    result = graph.collaboration_supervisor_node(_state())
    assert result.goto == "synthesizer"


def test_supervisor_falls_back_when_reassessment_fails(monkeypatch):
    def fail(_payload):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(invoke=fail),
    )
    monkeypatch.setattr(graph, "retry_call", lambda fn, **_kwargs: fn())
    result = graph.collaboration_supervisor_node(_state())
    assert result.goto == "synthesizer"


def test_supervisor_rejects_ticket_creation_and_empty_tasks(monkeypatch):
    for agent, task in [
        ("ticket_creation_agent", "Create a ticket"),
        ("hr_policy_agent", ""),
    ]:
        monkeypatch.setattr(
            graph,
            "_COLLABORATION_CHAIN",
            SimpleNamespace(
                invoke=lambda _payload, a=agent, t=task: SimpleNamespace(
                    action="delegate", agent=a, task=t
                )
            ),
        )
        result = graph.collaboration_supervisor_node(_state())
        assert result.goto == "synthesizer"



def test_supervisor_does_not_collaborate_on_greeting_or_ticket_preview(monkeypatch):
    called = []
    monkeypatch.setattr(
        graph,
        "_COLLABORATION_CHAIN",
        SimpleNamespace(invoke=lambda _payload: called.append(True)),
    )
    greeting = _state(
        agent_results=[{"agent": "general_conversation_agent", "answer": "Hello"}]
    )
    ticket = _state(
        agent_results=[{"agent": "ticket_creation_agent", "answer": "Preview"}]
    )
    assert graph.collaboration_supervisor_node(greeting).goto == "synthesizer"
    assert graph.collaboration_supervisor_node(ticket).goto == "synthesizer"
    assert called == []
