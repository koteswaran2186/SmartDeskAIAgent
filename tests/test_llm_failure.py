"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

from types import SimpleNamespace
from backend import graph


def test_specialist_llm_failure_returns_safe_fallback(monkeypatch):
    """ Verify the specialist llm failure returns safe fallback behavior and its expected result. """
    class BrokenLLM:
        """ Implement the BrokenLLM operation used by this module. """
        def invoke(self, _messages):
            """ Implement the invoke operation used by this module. """
            raise RuntimeError("provider credentials must not leak")
    monkeypatch.setattr(graph, "llm", BrokenLLM())
    result = graph._run_tool_agent(
        "general_conversation_agent",
        {"message": "hello", "task_description": "greeting", "conversation_history": []},
        [],
    )
    assert "temporarily unable" in result["answer"]
    assert "provider credentials" not in result["answer"]
    assert result["error"] == "llm_unavailable"


def test_synthesizer_uses_agent_answer_when_synthesis_llm_fails(monkeypatch):
    """ Verify the synthesizer uses agent answer when synthesis llm fails behavior and its expected result. """
    class BrokenChain:
        """ Implement the BrokenChain operation used by this module. """
        def invoke(self, _payload):
            """ Implement the invoke operation used by this module. """
            raise RuntimeError("provider down")
    monkeypatch.setattr(graph, "_SYNTHESIS_CHAIN", BrokenChain())
    result = graph.synthesizer_node({
        "message": "How do I request leave?",
        "agent_results": [
            {"agent": "hr_policy_agent", "answer": "Use the HR portal."},
            {"agent": "it_support_agent", "answer": "Not applicable."},
        ],
    })
    assert "Use the HR portal." in result["response"]["answer"]
