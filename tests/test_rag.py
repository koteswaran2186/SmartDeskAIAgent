"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

from types import SimpleNamespace
from backend import rag


def test_rag_returns_escalation_when_no_documents(monkeypatch):
    """ Verify the rag returns escalation when no documents behavior and its expected result. """
    monkeypatch.setattr(rag, "retrieve_knowledge", lambda _q, **_kwargs: [])
    result = rag.ask_knowledge_base("How do I request VPN access?")
    assert result["escalate"] is True
    assert result["retrieval_status"] == "no_retrieved_documents"


def test_rag_llm_failure_returns_safe_fallback(monkeypatch):
    """ Verify the rag llm failure returns safe fallback behavior and its expected result. """
    doc = SimpleNamespace(page_content="VPN access is requested in the IT portal.", metadata={"source": "it"})
    monkeypatch.setattr(rag, "retrieve_knowledge", lambda _q, **_kwargs: [(doc, 0.02, 0.9, 1.0)])
    class BrokenChain:
        """ Implement the BrokenChain operation used by this module. """
        def invoke(self, _payload):
            """ Implement the invoke operation used by this module. """
            raise RuntimeError("LLM unavailable")
    monkeypatch.setattr(rag, "grounded_chain", BrokenChain())
    result = rag.ask_knowledge_base("How do I request VPN access?")
    assert result["escalate"] is True
    assert result["generation_status"] == "failed_after_retry"
    assert "temporarily unavailable" in result["answer"]
