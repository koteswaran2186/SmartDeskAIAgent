"""Additional graph.py coverage tests; external services are mocked at boundaries."""
from types import SimpleNamespace

import pytest

from backend import graph


def test_explain_ticket_data_success_and_fallback(monkeypatch):
    """ Verify the explain ticket data success and fallback behavior and its expected result. """
    class Chain:
        """ Implement the Chain operation used by this module. """
        def invoke(self, payload):
            """ Implement the invoke operation used by this module. """
            return SimpleNamespace(answer=" Explained. ")
    monkeypatch.setattr(graph, "ticket_explanation_chain", Chain())
    monkeypatch.setattr(graph, "retry_call", lambda fn, **_: fn())
    assert graph._explain_ticket_data("q", {"key": "SD-1"}) == "Explained."

    def boom(*a, **k):
        """ Implement the boom operation used by this module. """
        raise RuntimeError("down")
    monkeypatch.setattr(graph, "retry_call", boom)
    assert graph._explain_ticket_data("q", [{"key": "SD-1"}]) == "I found 1 matching Jira ticket(s)."
    assert graph._explain_ticket_data("q", {"key": "SD-2", "status": "Open"}) == "Jira ticket SD-2 has status Open."
    assert graph._explain_ticket_data("q", "x") == "Jira ticket the requested ticket has status not available."


def test_remember_turn_email_from_content_and_message_limit(monkeypatch):
    """ Verify the remember turn email from content and message limit behavior and its expected result. """
    monkeypatch.setattr(graph, "_SESSION_MAX_MESSAGES", 2)
    store = {}
    monkeypatch.setattr(graph.session_store, "update", lambda cid, fn: fn(store))
    result = graph._remember_turn("c", "user", "Contact me at USER@EXAMPLE.COM")
    assert result["employee_email"] == "user@example.com"
    graph._remember_turn("c", "assistant", "answer")
    graph._remember_turn("c", "user", "third")
    assert len(store["messages"]) == 2
    assert "third" in store["active_issue_context"]


def test_prepare_ticket_success_and_invalid_draft(monkeypatch):
    """ Verify the prepare ticket success and invalid draft behavior and its expected result. """
    draft = SimpleNamespace(summary=" VPN ", description=" Help ", category="", priority="")
    monkeypatch.setattr(graph, "retry_call", lambda fn, **_: draft)
    monkeypatch.setattr(graph, "_set_pending_ticket", lambda *a: None)
    result = graph._prepare_ticket("c", "need vpn", "e@example.com")
    assert result["ticket_preview"]["summary"] == "VPN"
    assert result["ticket_preview"]["category"] == "General"

    bad = SimpleNamespace(summary="", description="", category="", priority="")
    monkeypatch.setattr(graph, "retry_call", lambda fn, **_: bad)
    with pytest.raises(ValueError):
        graph._prepare_ticket("c", "need vpn", None)


def test_confirmation_all_major_paths(monkeypatch):
    """ Verify the confirmation all major paths behavior and its expected result. """
    state = {"conversation_id": "c"}
    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _: {"type": "done"})
    assert graph._confirmation_agent(state)["response"]["type"] == "done"

    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _: None)
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: None)
    assert graph._confirmation_agent(state)["response"]["type"] == "no_pending_ticket"

    pending = {"summary": "VPN", "description": "help", "employee_email": "e@example.com"}
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: dict(pending))
    assert graph._confirmation_agent({**state, "confirm_ticket": None})["response"]["type"] == "ticket_confirmation"

    creating = {**pending, "creating": True}
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: creating)
    assert graph._confirmation_agent({**state, "confirm_ticket": True})["response"]["type"] == "ticket_creation_in_progress"

    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: dict(pending))
    completed = {}
    monkeypatch.setattr(graph, "_set_completed_ticket", lambda cid, r: completed.update(r))
    cancelled = graph._confirmation_agent({**state, "confirm_ticket": False})
    assert cancelled["response"]["type"] == "ticket_cancelled"

    invalid = {**state, "confirm_ticket": True, "jira_session": {}}
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: {"summary": "", "description": "", "employee_email": "bad"})
    invalid_result = graph._confirmation_agent(invalid)
    assert invalid_result["response"]["type"] == "ticket_confirmation"
    assert "field_errors" in invalid_result["response"]

    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: dict(pending))
    cleared = []
    monkeypatch.setattr(graph, "_clear_pending_ticket", lambda cid: cleared.append(cid))
    no_jira = graph._confirmation_agent({**state, "confirm_ticket": True})
    assert no_jira["response"]["type"] == "jira_not_connected"
    assert cleared == ["c"]


def test_confirmation_duplicate_created_status_failure_and_errors(monkeypatch):
    """ Verify the confirmation duplicate created status failure and errors behavior and its expected result. """
    pending = {"summary": "VPN", "description": "help", "employee_email": "e@example.com", "priority": "Medium", "labels": []}
    base = {"conversation_id": "c", "confirm_ticket": True, "jira_session": {"site_url": "https://jira"}}
    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _: None)
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: dict(pending))
    monkeypatch.setattr(graph.session_store, "update", lambda cid, fn: fn({"pending_ticket": dict(pending)}))
    monkeypatch.setattr(graph, "_find_duplicate_ticket", lambda *_: {"key": "SD-9", "status": "Open"})
    stored = []
    monkeypatch.setattr(graph, "_set_completed_ticket", lambda cid, r: stored.append(r))
    duplicate = graph._confirmation_agent(base)
    assert duplicate["response"]["type"] == "duplicate_ticket_found"
    assert duplicate["response"]["duplicate_ticket"]["url"].endswith("/browse/SD-9")

    monkeypatch.setattr(graph, "_find_duplicate_ticket", lambda *_: None)
    monkeypatch.setattr(graph, "create_ticket", lambda *a, **k: {"key": "SD-10", "summary": "VPN"})
    monkeypatch.setattr(graph, "get_ticket_status", lambda *a, **k: {"status": "Open", "priority": "High"})
    monkeypatch.setattr(graph, "_remember_ticket_key", lambda *a: None)
    created = graph._confirmation_agent(base)
    assert created["response"]["type"] == "ticket_created"
    assert created["response"]["ticket"]["status"] == "Open"

    def status_boom(*a, **k):
        """ Implement the status boom operation used by this module. """
        raise RuntimeError("status unavailable")
    monkeypatch.setattr(graph, "get_ticket_status", status_boom)
    created2 = graph._confirmation_agent(base)
    assert "status refresh unavailable" in created2["response"]["ticket"]["status"]

    monkeypatch.setattr(graph, "create_ticket", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("may already have been created")))
    err = graph._confirmation_agent(base)
    assert err["response"]["retryable"] is False

    monkeypatch.setattr(graph, "create_ticket", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad fields")))
    err2 = graph._confirmation_agent(base)
    assert err2["response"]["retryable"] is True


def test_confirmation_already_creating_and_overrides(monkeypatch):
    """ Verify the confirmation already creating and overrides behavior and its expected result. """
    pending = {"summary": "VPN", "description": "old", "employee_email": "OLD@EXAMPLE.COM"}
    monkeypatch.setattr(graph, "_get_completed_ticket", lambda _: None)
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: {**pending, "creating": True})
    def update(_cid, fn):
        """ Write or update a serialized session/checkpoint value in Redis. """
        fn({"pending_ticket": {"creating": True}})
    monkeypatch.setattr(graph.session_store, "update", update)
    result = graph._confirmation_agent({"conversation_id":"c", "confirm_ticket":True, "jira_session":{}, "employee_email":"NEW@example.com", "ticket_description_override":"new", "ticket_fields":{"employee_id":"E1"}})
    assert result["response"]["type"] == "ticket_creation_in_progress"


def test_explicit_ticket_and_search_query(monkeypatch):
    """ Verify the explicit ticket and search query behavior and its expected result. """
    captured = {}
    monkeypatch.setattr(graph.session_store, "update", lambda cid, fn: captured.update(fn({})))
    disconnected = graph.explicit_ticket_agent({"conversation_id":"c", "message":"create ticket"})
    assert disconnected["response"]["type"] == "jira_not_connected"
    assert captured == {}

    monkeypatch.setattr(graph, "_prepare_ticket", lambda *a, **k: {"type":"ticket_confirmation"})
    connected = graph.explicit_ticket_agent({"conversation_id":"c", "message":"create ticket", "jira_session":{"site_url":"https://jira.example"}, "conversation_history":[], "ticket_fields":{}})
    assert connected["response"]["type"] == "ticket_confirmation"
    for raw, expected in [("check if jira ticket exists for VPN?", "VPN"), ("search jira for laptop issue!", "laptop issue"), ("tickets for email problem", "email problem"), ("random?", "random")]:
        assert graph._ticket_search_query(raw) == expected


def test_ticket_status_agent_paths(monkeypatch):
    """ Verify the ticket status agent paths behavior and its expected result. """
    assert graph.ticket_status_agent({"message":"SD-1"})["response"]["type"] == "jira_not_connected"
    session = {"site_url":"https://jira"}
    class Tool:
        """ Implement the Tool operation used by this module. """
        def invoke(self, payload): return {"key": payload["issue_key"], "status":"Open"}
    monkeypatch.setattr(graph, "build_jira_ticket_status_tool", lambda *a: Tool())
    monkeypatch.setattr(graph, "_explain_ticket_data", lambda *a: "details")
    by_key = graph.ticket_status_agent({"jira_session":session, "message":"status SD-12", "employee_email":"e@example.com"})
    assert by_key["response"]["type"] == "ticket_details"

    class MissingTool:
        """ Implement the MissingTool operation used by this module. """
        def invoke(self, payload): return "No ticket found"
    monkeypatch.setattr(graph, "build_jira_ticket_status_tool", lambda *a: MissingTool())
    assert graph.ticket_status_agent({"jira_session":session, "message":"SD-12"})["response"]["type"] == "ticket_status_error"

    monkeypatch.setattr(graph, "get_employee_tickets", lambda *a, **k: [])
    monkeypatch.setattr(graph, "_explain_ticket_data", lambda *a: "none")
    by_email = graph.ticket_status_agent({"jira_session":session, "message":"my tickets", "employee_email":"e@example.com"})
    assert "No Jira tickets" in by_email["response"]["message"]
    assert graph.ticket_status_agent({"jira_session":session, "message":"hi"})["response"]["type"] == "request_email"

    monkeypatch.setattr(graph, "search_tickets_by_query", lambda *a, **k: [{"key":"SD-2"}])
    by_query = graph.ticket_status_agent({"jira_session":session, "message":"search jira for VPN"})
    assert by_query["response"]["lookup"] == "query"

    monkeypatch.setattr(graph, "get_employee_tickets", lambda *a, **k: (_ for _ in ()).throw(KeyError("missing")))
    assert graph.ticket_status_agent({"jira_session":session, "message":"my tickets", "employee_email":"e@example.com"})["response"]["message"] == "No ticket found"
    monkeypatch.setattr(graph, "get_employee_tickets", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert graph.ticket_status_agent({"jira_session":session, "message":"my tickets", "employee_email":"e@example.com"})["response"]["type"] == "ticket_status_error"


def test_route_and_orchestrator_paths(monkeypatch):
    """ Verify the route and orchestrator paths behavior and its expected result. """
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: {"x":1})
    assert graph.route_by_intent({"conversation_id":"c", "intent":"knowledge"}) == "confirmation"
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: None)
    assert graph.route_by_intent({"conversation_id":"c", "confirm_ticket":False, "intent":"knowledge"}) == "confirmation"
    assert graph.route_by_intent({"conversation_id":"c", "intent":"other"}) == "other"
    assert graph.route_by_intent({"conversation_id":"c", "intent":"knowledge"}) == "orchestrator"

    greeting = graph.orchestrator_node({"intent":"greeting", "conversation_id":"c", "message":"hi"})
    assert greeting.update["selected_agents"] == ["general_conversation_agent"]

    task = SimpleNamespace(agent="it_support_agent", task="VPN")
    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: SimpleNamespace(tasks=[task]))
    routed = graph.orchestrator_node({"intent":"knowledge", "message":"VPN", "conversation_history":[]})
    assert routed.update["selected_agents"] == ["it_support_agent"]

    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: (_ for _ in ()).throw(RuntimeError("router")))
    fallback = graph.orchestrator_node({"intent":"create_ticket", "message":"create ticket", "conversation_history":[]})
    assert fallback.update["selected_agents"] == ["ticket_creation_agent"]
    empty = graph.orchestrator_node({"intent":"knowledge", "message":"unrelated", "conversation_history":[]})
    assert empty.update["response"]["type"] == "clarification"


def test_run_tool_agent_no_tools_and_tool_loop(monkeypatch):
    """ Verify the run tool agent no tools and tool loop behavior and its expected result. """
    state = {"message":"VPN", "task_description":"VPN", "conversation_history":[]}
    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: SimpleNamespace(content="answer"))
    result = graph._run_tool_agent("general_conversation_agent", state, [])
    assert result["answer"] == "answer"

    class Tool:
        """ Implement the Tool operation used by this module. """
        name = "known"
        def invoke(self, args): return '{"sources":[{"title":"A"}]}'
    class Model:
        """ Implement the Model operation used by this module. """
        def __init__(self): self.calls=0
        def invoke(self, messages):
            """ Implement the invoke operation used by this module. """
            self.calls += 1
            if self.calls == 1: return SimpleNamespace(content="", tool_calls=[{"name":"known","args":{},"id":"1"},{"name":"missing","args":{},"id":"2"}])
            return SimpleNamespace(content="final", tool_calls=[])
    model = Model()
    class FakeLLM:
        """ Implement the FakeLLM operation used by this module. """
        def bind_tools(self, tools): return model
        def invoke(self, messages): return SimpleNamespace(content="final fallback", tool_calls=[])
    monkeypatch.setattr(graph, "llm", FakeLLM())
    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: fn())
    result2 = graph._run_tool_agent("it_support_agent", state, [Tool()])
    assert result2["answer"] == "final"
    assert result2["sources"] == [{"title":"A"}]

    class BindFailureLLM:
        """ Implement the BindFailureLLM operation used by this module. """
        def bind_tools(self, tools): raise RuntimeError("bind")
        def invoke(self, messages): raise RuntimeError("unused")
    monkeypatch.setattr(graph, "llm", BindFailureLLM())
    # Binding errors occur before the guarded invoke loop.
    with pytest.raises(RuntimeError):
        graph._run_tool_agent("it_support_agent", state, [Tool()])

class DummyTool:
    """ Implement the DummyTool operation used by this module. """
    name = "dummy_tool"

    def invoke(self, args):
        """ Implement the invoke operation used by this module. """
        return "dummy result"

def test_tool_agent_failures_and_specialist_wrappers(monkeypatch):
    """ Verify the tool agent failures and specialist wrappers behavior and its expected result. """
    state = {"message":"VPN", "task_description":"VPN", "conversation_history":[]}
    class InvokeFailureModel:
        """ Implement the InvokeFailureModel operation used by this module. """
        def invoke(self, messages): raise RuntimeError("down")
    class InvokeFailureLLM:
        """ Implement the InvokeFailureLLM operation used by this module. """
        def bind_tools(self, tools): return InvokeFailureModel()
        def invoke(self, messages): raise RuntimeError("down")
    monkeypatch.setattr(graph, "llm", InvokeFailureLLM())
    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: fn())
    assert graph._run_tool_agent("general_conversation_agent", state, [DummyTool()])["error"] == "llm_unavailable"

    monkeypatch.setattr(graph, "build_knowledge_agent_tool", lambda *a: object())
    monkeypatch.setattr(graph, "_run_tool_agent", lambda *a: {"answer":"a", "sources":[]})
    assert graph.hr_policy_agent(state)["agent_results"][0]["agent"] == "hr_policy_agent"
    assert graph.it_support_agent(state)["agent_results"][0]["agent"] == "it_support_agent"
    monkeypatch.setattr(graph, "build_jira_agent_tools", lambda *a: [])
    assert graph.jira_agent(state)["agent_results"][0]["answer"] == "Jira is not connected. Please connect your Jira account to look up tickets."
    monkeypatch.setattr(graph, "explicit_ticket_agent", lambda s: {"response":{"message":"preview"}})
    assert graph.ticket_creation_agent(state)["agent_results"][0]["answer"] == "preview"


def test_synthesizer_paths(monkeypatch):
    """ Verify the synthesizer paths behavior and its expected result. """
    assert graph.synthesizer_node({"agent_results":[]})["response"]["type"] == "error"
    one = graph.synthesizer_node({"agent_results":[{"agent":"it_support_agent","task":"VPN","answer":"Use VPN","sources":[{"id":1},{"id":1},{"id":2},{"id":3},{"id":4}]}]})
    assert one["response"]["type"] == "multi_agent_response"
    assert len(one["response"]["sources"]) == 3

    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: SimpleNamespace(content="merged"))
    two = graph.synthesizer_node({"message":"VPN", "agent_results":[{"agent":"a","answer":"A","sources":[]},{"agent":"b","answer":"B","sources":[]}]})
    assert two["response"]["answer"] == "merged"

    monkeypatch.setattr(graph, "retry_call", lambda fn, **k: (_ for _ in ()).throw(RuntimeError("merge")))
    fallback = graph.synthesizer_node({"agent_results":[{"agent":"a","answer":"A","sources":[]},{"agent":"b","answer":"B","sources":[]}]})
    assert "**A**" in fallback["response"]["answer"]

    ticket = {"type":"ticket_created", "answer":"raw https://jira/x", "url":"https://jira/x", "ticket":{"url":"https://jira/x"}, "tickets":[{"url":"https://jira/x"}]}
    out = graph.synthesizer_node({"agent_results":[{"agent":"ticket_creation_agent","answer":"created","sources":[],"response":ticket}]})
    assert out["response"]["type"] == "ticket_created"
    assert "url" not in out["response"]


def test_build_graph_and_clarification():
    """ Verify the build graph and clarification behavior and its expected result. """
    built = graph.build_smartdesk_graph()
    assert built is not None
    assert graph.clarification_node({})["response"]["type"] == "clarification"


def test_run_impl_validation_and_debug(monkeypatch):
    """ Verify the run impl validation and debug behavior and its expected result. """
    with pytest.raises(ValueError):
        graph._run_smartdesk_graph_impl(conversation_id="", message="x")
    with pytest.raises(ValueError):
        graph._run_smartdesk_graph_impl(conversation_id="c", message="")

    monkeypatch.setattr(graph, "_remember_turn", lambda *a, **k: {"employee_email":k.get("employee_email"), "messages":[], "last_ticket_key":None, "active_issue_context":""})
    monkeypatch.setattr(graph, "_get_pending_ticket", lambda _: None)
    monkeypatch.setattr(graph, "retrieve_cached_employee_answer", lambda *a: None)
    monkeypatch.setattr(graph, "retrieve_employee_conversation_history", lambda *a, **k: [])
    monkeypatch.setattr(graph, "remember_employee_turn", lambda *a: None)
    monkeypatch.setattr(graph, "query_intent_chain", SimpleNamespace(invoke=lambda p: SimpleNamespace(intent="other")))
    monkeypatch.setattr(graph, "smartdesk_graph", SimpleNamespace(invoke=lambda state, config: {"response":{"type":"ok"}, "rag_result":{"sources":[{"excerpt":"x"}]}}))
    monkeypatch.setattr(graph, "_remember_assistant_response", lambda *a: None)
    monkeypatch.setattr(
        graph,
        "context_manager",
        SimpleNamespace(
            prompt_context=lambda _c: {
                "context_summary": "", "context_recent_turns": [], "active_task": "",
                "current_intent": "other", "task_status": "idle", "collected_information": {},
            },
            update_context=lambda *_a, **_k: {},
            record_result=lambda *_a, **_k: None,
        ),
    )
    monkeypatch.setattr(graph, "session_store", SimpleNamespace(checkpoint_thread_id=lambda c: "t",get=lambda c: {},update=lambda c, updater: updater({}),))
    monkeypatch.setattr(graph, "retrieval_budget", lambda n: __import__('contextlib').nullcontext())
    monkeypatch.setattr(graph, "tracing_context", lambda **k: __import__('contextlib').nullcontext())
    result = graph._run_smartdesk_graph_impl(conversation_id="c", message="hello", return_debug=True)
    assert result["type"] == "ok"
    assert result["_debug"]["context"] == "x"
