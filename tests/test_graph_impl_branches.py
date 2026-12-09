from __future__ import annotations

import json
import time
from types import SimpleNamespace

from backend import graph


def _patch_impl_basics(monkeypatch, *, session=None, messages=None):
    store = dict(session or {})

    monkeypatch.setattr(
        graph,
        "_remember_turn",
        lambda *_a, **_kw: {
            "employee_email": "emp@example.com",
            "messages": list(messages or []),
            "last_ticket_key": None,
            "active_issue_context": "",
        },
    )
    monkeypatch.setattr(graph.context_manager, "prompt_context", lambda *_a: {})
    monkeypatch.setattr(graph.context_manager, "update_context", lambda *_a: None)
    monkeypatch.setattr(graph.context_manager, "record_result", lambda *_a, **_kw: None)
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda *_a: None)
    monkeypatch.setattr(graph, "_remember_assistant_response", lambda *_a, **_kw: None)
    monkeypatch.setattr(graph.session_store, "get", lambda *_a: store)

    def update(_cid, fn):
        updated = fn(store)
        if updated is not None:
            store.clear()
            store.update(updated)
        return store

    monkeypatch.setattr(graph.session_store, "update", update)
    return store


def test_pending_escalation_decline_expire_accept_and_reprompt(monkeypatch):
    store = _patch_impl_basics(
        monkeypatch,
        session={"pending_escalation": {"original_query": "VPN broken", "created_at": time.time()}},
    )
    res = graph._run_smartdesk_graph_impl(conversation_id="c1", message="no")
    assert res["type"] == "escalation_declined"
    assert "pending_escalation" not in store

    store["pending_escalation"] = {"original_query": "VPN broken", "created_at": time.time()}
    res = graph._run_smartdesk_graph_impl(conversation_id="c1", message="maybe")
    assert res["type"] == "escalation"
    assert res["requires_consent"] is True

    store["pending_escalation"] = {"original_query": "VPN broken", "created_at": 0}
    monkeypatch.setattr(graph, "check_input", lambda _m: None)
    res = graph._run_smartdesk_graph_impl(conversation_id="c1", message="tell me a joke")
    assert res["type"] == "clarification"

    store["pending_escalation"] = {"original_query": "VPN broken", "created_at": time.time()}
    seen = {}
    monkeypatch.setattr(
        graph.smartdesk_graph,
        "invoke",
        lambda state, config=None: seen.update(state) or {"response": {"type": "ticket_confirmation"}},
    )
    res = graph._run_smartdesk_graph_impl(conversation_id="c1", message="yes please")
    assert res["type"] == "ticket_confirmation"
    assert seen["intent"] == "create_ticket"
    assert "VPN broken" in seen["message"]


def test_impl_blocked_cache_history_and_classifier_fallback(monkeypatch):
    _patch_impl_basics(monkeypatch)
    monkeypatch.setattr(graph, "check_input", lambda _m: {"type": "blocked", "message": "blocked"})
    blocked = graph._run_smartdesk_graph_impl(
        conversation_id="c2",
        message="bad",
        return_debug=True,
    )
    assert blocked["_debug"]["intent"] == "blocked"

    monkeypatch.setattr(graph, "check_input", lambda _m: None)
    monkeypatch.setattr(graph, "retrieve_cached_employee_answer", lambda *_a: {"answer": "15 days"})
    monkeypatch.setattr(graph, "remember_employee_turn", lambda *_a: None)
    cached = graph._run_smartdesk_graph_impl(
        conversation_id="c2",
        message="leave balance?",
        employee_id="e1",
    )
    assert cached["cache_hit"] is True
    assert cached["answer"] == "15 days"

    monkeypatch.setattr(graph, "retrieve_cached_employee_answer", lambda *_a: None)
    monkeypatch.setattr(
        graph,
        "retrieve_employee_conversation_history",
        lambda *_a, **_kw: [
            {"role": "user", "content": "VPN setup?", "conversation_hash": "h1", "created_at": 1},
            {"role": "assistant", "content": "Use GlobalProtect.", "conversation_hash": "h1", "created_at": 2},
        ],
    )
    hist = graph._run_smartdesk_graph_impl(
        conversation_id="c2",
        message="what questions did i ask?",
        employee_id="e1",
    )
    assert hist["type"] == "conversation_history"
    assert "Use GlobalProtect." in hist["answer"]

    monkeypatch.setattr(graph, "retrieve_employee_conversation_history", lambda *_a, **_kw: [])
    empty_hist = graph._run_smartdesk_graph_impl(
        conversation_id="c2",
        message="what questions did i ask?",
        employee_id="e1",
    )
    assert "couldn't find" in empty_hist["answer"].lower()

    monkeypatch.setattr(graph, "retry_call", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("down")))
    monkeypatch.setattr(
        graph.smartdesk_graph,
        "invoke",
        lambda state, config=None: {"response": {"type": "ok", "intent": state["intent"]}},
    )
    greet = graph._run_smartdesk_graph_impl(conversation_id="c2", message="hello!")
    assert greet["intent"] == "greeting"


def test_run_tool_agent_unknown_tool_generation_failed_and_final_pass(monkeypatch):
    class FakeTool:
        name = "kb"

        def invoke(self, _args):
            return json.dumps({"retrieval_status": "generation_failed", "sources": [{"title": "Doc"}]})

    responses = iter([
        SimpleNamespace(
            content="",
            tool_calls=[
                {"name": "missing", "args": {}, "id": "1"},
                {"name": "kb", "args": {}, "id": "2"},
            ],
        ),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "3"}]),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "4"}]),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "5"}]),
    ])

    class FakeBoundModel:
        def invoke(self, _messages):
            return next(responses)

    class FakeLLM:
        def bind_tools(self, _tools):
            return FakeBoundModel()

        def invoke(self, _messages):
            return SimpleNamespace(content="fallback summary")

    monkeypatch.setattr(graph, "llm", FakeLLM())
    out = graph._run_tool_agent(
        "hr_policy_agent",
        {"message": "policy?", "conversation_history": []},
        [FakeTool()],
    )
    assert out["retrieval_status"] == "generation_failed"
    assert out["answer"] == "fallback summary"
    assert out["sources"] == [{"title": "Doc"}]

def test_remember_assistant_response_ticket_created_and_error_swallow(monkeypatch):
    turns = []
    monkeypatch.setattr(graph, "_remember_turn", lambda cid, role, content: turns.append((cid, role, content)))
    monkeypatch.setattr(graph, "remember_employee_turn", lambda *_a: (_ for _ in ()).throw(RuntimeError("db")))
    monkeypatch.setattr(graph, "remember_employee_query_answer", lambda *_a: (_ for _ in ()).throw(RuntimeError("cache")))

    graph._remember_assistant_response(
        "c3",
        {"type": "ticket_created", "ticket": {"key": "SD-9", "summary": "Laptop boot loop"}},
        employee_id="e1",
        user_question="Laptop won't boot",
    )
    graph._remember_assistant_response(
        "c3",
        {"type": "knowledge", "answer": "Try safe mode."},
        employee_id="e1",
        user_question="Laptop won't boot",
    )

    assert turns[0] == ("c3", "assistant", "Created Jira ticket SD-9: Laptop boot loop")
    assert turns[1] == ("c3", "assistant", "Try safe mode.")


def test_confirmation_validation_creating_race_and_ambiguous_error(monkeypatch):
    pending = {"summary": "", "description": "desc", "employee_email": "bad-email"}
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: dict(pending))
    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _cid: None)

    invalid = graph._confirmation_agent({
        "conversation_id": "c4",
        "confirm_ticket": True,
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert "summary" in invalid["response"]["field_errors"]
    assert "employee_email" in invalid["response"]["field_errors"]

    valid_pending = {"summary": "VPN", "description": "Cannot connect", "employee_email": "emp@example.com"}
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: dict(valid_pending))
    monkeypatch.setattr(graph.session_store, "update", lambda _cid, fn: fn({"pending_ticket": {"creating": True}}))
    in_prog = graph._confirmation_agent({
        "conversation_id": "c4",
        "confirm_ticket": True,
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert in_prog["response"]["type"] == "ticket_creation_in_progress"

    mem = {"pending_ticket": dict(valid_pending)}
    monkeypatch.setattr(graph.session_store, "update", lambda _cid, fn: fn(mem))
    monkeypatch.setattr(graph, "_find_duplicate_ticket", lambda *_a: None)
    monkeypatch.setattr(
        graph,
        "create_ticket",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("did not return a definitive response")),
    )
    err = graph._confirmation_agent({
        "conversation_id": "c4",
        "confirm_ticket": True,
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert err["response"]["type"] == "ticket_creation_error"
    assert err["response"]["retryable"] is False
    assert "creating" not in mem["pending_ticket"]


def test_ticket_status_exception_mapping(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_employee_tickets",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyError("missing")),
    )
    not_found = graph.ticket_status_agent({
        "conversation_id": "c5",
        "message": "my tickets",
        "employee_email": "emp@example.com",
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert not_found["response"]["message"] == "No ticket found"

    monkeypatch.setattr(
        graph,
        "get_employee_tickets",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("connection reset")),
    )
    generic = graph.ticket_status_agent({
        "conversation_id": "c5",
        "message": "my tickets",
        "employee_email": "emp@example.com",
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert "Unable to retrieve" in generic["response"]["message"]


def test_orchestrator_router_fallback_paths(monkeypatch):
    monkeypatch.setattr(graph, "retry_call", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("router down")))

    it_cmd = graph.orchestrator_node({"conversation_id": "c6", "intent": "knowledge", "message": "VPN keeps dropping"})
    hr_cmd = graph.orchestrator_node({"conversation_id": "c6", "intent": "knowledge", "message": "sick leave policy"})
    jira_cmd = graph.orchestrator_node({"conversation_id": "c6", "intent": "ticket_status", "message": "check status"})
    none_cmd = graph.orchestrator_node({"conversation_id": "c6", "intent": "knowledge", "message": "miscellaneous"})

    assert it_cmd.goto[0].node == "it_support_agent"
    assert hr_cmd.goto[0].node == "hr_policy_agent"
    assert jira_cmd.goto[0].node == "jira_agent"
    assert none_cmd.update["response"]["type"] == "clarification"


def test_run_tool_agent_grounded_tool_error_and_final_llm_failure(monkeypatch):
    class FlakyTool:
        name = "kb"

        def __init__(self):
            self.calls = 0

        def invoke(self, _args):
            self.calls += 1
            if self.calls == 1:
                return json.dumps({"retrieval_status": "grounded_answer", "sources": [{"title": "Policy"}]})
            raise RuntimeError("tool down")

    tool = FlakyTool()
    steps = iter([
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "1"}]),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "2"}]),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "3"}]),
        SimpleNamespace(content="", tool_calls=[{"name": "kb", "args": {}, "id": "4"}]),
    ])

    class Bound:
        def invoke(self, _msgs):
            return next(steps)

    class FailingFinalLLM:
        def bind_tools(self, _tools):
            return Bound()

        def invoke(self, _msgs):
            raise RuntimeError("llm down")

    monkeypatch.setattr(graph, "llm", FailingFinalLLM())
    out = graph._run_tool_agent("it_support_agent", {"message": "vpn", "conversation_history": []}, [tool])
    assert out["retrieval_status"] == "grounded_answer"
    assert out["escalate"] is False
    assert "temporarily unable" in out["answer"].lower()


def test_impl_long_term_memory_and_memory_error_fallback(monkeypatch):
    _patch_impl_basics(monkeypatch)
    monkeypatch.setattr(graph, "check_input", lambda _m: None)
    monkeypatch.setattr(graph, "retrieve_cached_employee_answer", lambda *_a: None)
    monkeypatch.setattr(graph, "retrieve_employee_conversation_history", lambda *_a, **_kw: [])
    monkeypatch.setattr(graph, "remember_employee_turn", lambda *_a: None)
    monkeypatch.setattr(graph, "remember_employee_message", lambda *_a: None)
    monkeypatch.setattr(graph, "retrieve_employee_memories", lambda *_a, **_kw: ["Prefers email"])
    monkeypatch.setattr(graph, "format_memory_context", lambda facts: "Memory: " + ", ".join(facts))
    monkeypatch.setattr(
        graph,
        "retry_call",
        lambda *_a, **_kw: SimpleNamespace(intent="knowledge"),
    )

    seen = {}
    monkeypatch.setattr(
        graph.smartdesk_graph,
        "invoke",
        lambda state, config=None: seen.update(state) or {"response": {"type": "multi_agent_response", "answer": "ok"}},
    )
    graph._run_smartdesk_graph_impl(conversation_id="c7", message="VPN help", employee_id="e1")
    assert seen["conversation_history"][0] == {"role": "memory", "content": "Memory: Prefers email"}

    monkeypatch.setattr(graph, "remember_employee_message", lambda *_a: (_ for _ in ()).throw(RuntimeError("mem down")))
    res = graph._run_smartdesk_graph_impl(conversation_id="c7", message="VPN help", employee_id="e1")
    assert res["answer"] == "ok"

def test_duplicate_check_unknown_key_and_confirmation_edge_states(monkeypatch):
    monkeypatch.setattr(
        graph,
        "get_employee_tickets",
        lambda *_a, **_kw: [{"key": "SD-1", "summary": "Different issue", "description": "x"}],
    )
    monkeypatch.setattr(
        graph,
        "retry_call",
        lambda *_a, **_kw: SimpleNamespace(is_duplicate=True, matching_ticket_key="SD-999", reason="guess"),
    )
    assert graph._find_duplicate_ticket({}, {"employee_email": "e@x.com", "summary": "VPN"}) is None

    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _cid: None)
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _cid: {"summary": "s", "description": "d", "creating": True})
    res_prog = graph._confirmation_agent({"conversation_id": "g1", "confirm_ticket": True})
    assert res_prog["response"]["type"] == "ticket_creation_in_progress"

    monkeypatch.setattr(
        graph,
        "_get_pending_ticket",
        lambda _cid: {"summary": "s", "description": "d", "employee_email": "e@x.com"},
    )
    res_preview = graph._confirmation_agent({
        "conversation_id": "g1",
        "confirm_ticket": None,
        "employee_email": "EMP@X.COM",
        "ticket_description_override": "Updated details",
        "ticket_fields": {"priority": "High"},
    })
    assert res_preview["response"]["type"] == "ticket_confirmation"
    assert res_preview["response"]["ticket_preview"]["description"] == "Updated details"
    assert res_preview["response"]["ticket_preview"]["priority"] == "High"


def test_ticket_status_followup_uses_last_ticket_key(monkeypatch):
    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _cid: {})

    class FakeStatusTool:
        def invoke(self, args):
            return {"key": args["issue_key"], "status": "In Progress"}

    monkeypatch.setattr(graph, "build_jira_ticket_status_tool", lambda *_a: FakeStatusTool())
    monkeypatch.setattr(graph, "_explain_ticket_data", lambda *_a: "Ticket SD-42 is in progress.")

    res = graph.ticket_status_agent({
        "conversation_id": "g2",
        "message": "what is its status?",
        "last_ticket_key": "SD-42",
        "jira_session": {"site_url": "https://atlassian.net"},
    })
    assert res["response"]["type"] == "ticket_details"
    assert res["response"]["ticket"]["key"] == "SD-42"


def test_tool_agent_non_json_output_and_jira_unconnected(monkeypatch):
    class TextTool:
        name = "raw_tool"

        def invoke(self, _args):
            return "plain text output"

    steps = iter([
        SimpleNamespace(content="", tool_calls=[{"name": "raw_tool", "args": {}, "id": "1"}]),
        SimpleNamespace(content="done", tool_calls=[]),
    ])

    class Bound:
        def invoke(self, _msgs):
            return next(steps)

    monkeypatch.setattr(graph, "llm", SimpleNamespace(bind_tools=lambda _t: Bound()))
    out = graph._run_tool_agent("it_support_agent", {"message": "help", "conversation_history": []}, [TextTool()])
    assert out["answer"] == "done"

    unconnected = graph.jira_agent({"task_description": "check SD-1", "jira_session": None})
    assert "not connected" in unconnected["agent_results"][0]["answer"].lower()


def test_synthesizer_empty_results(monkeypatch):
    res = graph.synthesizer_node({"agent_results": []})
    assert res["response"]["type"] == "error"


def test_impl_cache_history_errors_ticket_status_override_and_wrapper(monkeypatch):
    _patch_impl_basics(monkeypatch)
    monkeypatch.setattr(graph, "check_input", lambda _m: None)
    monkeypatch.setattr(
        graph,
        "retrieve_cached_employee_answer",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("cache down")),
    )
    monkeypatch.setattr(
        graph,
        "retrieve_employee_conversation_history",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("hist read down")),
    )
    monkeypatch.setattr(
        graph,
        "remember_employee_turn",
        lambda *_a: (_ for _ in ()).throw(RuntimeError("hist write down")),
    )
    monkeypatch.setattr(graph, "remember_employee_message", lambda *_a: None)
    monkeypatch.setattr(graph, "retrieve_employee_memories", lambda *_a, **_kw: [])
    monkeypatch.setattr(graph, "format_memory_context", lambda _f: "")
    monkeypatch.setattr(graph.context_manager, "record_result", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ctx")))

    seen = {}
    monkeypatch.setattr(
        graph.smartdesk_graph,
        "invoke",
        lambda state, config=None: seen.update(state) or {"response": {"type": "ticket_status", "answer": "ok"}},
    )
    res = graph.run_smartdesk_graph(
        conversation_id="g3",
        message="check my tickets",
        intent="ticket_status",
        employee_id="e1",
    )
    assert seen["intent"] == "ticket_status"
    assert res["type"] == "ticket_status"
