"""Hybrid RAG lexical ranking, retrieval budgets and response-shape tests."""
from types import SimpleNamespace
from backend import rag


def test_retrieval_budget_caps_and_restores_context():
    """ Verify the retrieval budget caps and restores context behavior and its expected result. """
    assert rag._RetrievalBudget(-2).take(3) == 0
    budget = rag._RetrievalBudget(2)
    assert budget.take(1) == 1
    assert budget.take(5) == 1
    assert budget.take(1) == 0
    with rag.retrieval_budget(1):
        assert rag._ACTIVE_RETRIEVAL_BUDGET.get().take(2) == 1
    assert rag._ACTIVE_RETRIEVAL_BUDGET.get() is None


def test_tokens_bm25_rank_and_source_record():
    """ Verify the tokens bm25 rank and source record behavior and its expected result. """
    assert rag._tokens("The VPN-access VPN") == ["the", "vpn-access", "vpn"]
    index = {
        "documents": [SimpleNamespace(page_content="vpn access", metadata={}), SimpleNamespace(page_content="payroll policy", metadata={})],
        "doc_lengths": [2, 2], "average_length": 2,
        "document_frequency": {"vpn": 1, "access": 1, "payroll": 1, "policy": 1},
        "term_frequencies": [{"vpn": 1, "access": 1}, {"payroll": 1, "policy": 1}],
    }
    assert rag._bm25_rank("vpn access", index, 5)[0][0] == 0
    assert rag._bm25_rank("unmatched", index, 5) == []
    record = rag._source_record(SimpleNamespace(page_content="text", metadata={}), 0.12345678, dense_score=0.5)
    assert record["source"] == "unknown"
    assert record["hybrid_score"] == 0.123457
    assert record["dense_score"] == 0.5


def test_bm25_index_builds_and_reuses_cache(monkeypatch):
    """ Verify the bm25 index builds and reuses cache behavior and its expected result. """
    docs = ["VPN access portal", "Payroll tax policy"]
    metadata = [{"source": "it", "record_id": "1"}, {"source": "hr", "record_id": "2"}]
    calls = []
    collection = SimpleNamespace(
        count=lambda: 2,
        get=lambda **kw: calls.append(tuple(kw.get("include") or ())) or {"documents": docs, "metadatas": metadata},
    )
    monkeypatch.setattr(rag, "vector_db", SimpleNamespace(_collection=collection))
    rag.invalidate_bm25_cache()

    first = rag._get_bm25_index()
    second = rag._get_bm25_index()
    assert first is second
    assert len(first["documents"]) == 2
    assert calls.count(("documents", "metadatas")) == 1



def test_ask_knowledge_base_empty_and_insufficient_context(monkeypatch):
    """ Verify the ask knowledge base empty and insufficient context behavior and its expected result. """
    assert rag.ask_knowledge_base("  ")["answer"] == "Please enter a question."
    doc = SimpleNamespace(page_content="unrelated", metadata={})
    monkeypatch.setattr(rag, "retrieve_knowledge", lambda _q, **_kwargs: [(doc, 0.01, 0.01, 0.0)])
    result = rag.ask_knowledge_base("unknown query")
    assert result["retrieval_status"] == "below_confidence_threshold"
    assert result["generation_status"] == "not_run_low_confidence"


def test_ask_knowledge_base_insufficient_generated_answer(monkeypatch):
    """ Verify the ask knowledge base insufficient generated answer behavior and its expected result. """
    doc = SimpleNamespace(page_content="Some evidence", metadata={"source": "hr"})
    monkeypatch.setattr(rag, "retrieve_knowledge", lambda _q, **_kwargs: [(doc, 0.02, 0.8, 0.1)])
    class Chain:
        """ Implement the Chain operation used by this module. """
        def invoke(self, _payload):
            """ Implement the invoke operation used by this module. """
            return SimpleNamespace(answer="", sufficient_context=False)
    monkeypatch.setattr(rag, "grounded_chain", Chain())
    result = rag.ask_knowledge_base("question")
    assert result["escalate"] is True
    assert result["retrieval_status"] == "insufficient_evidence"
    assert result["answer"] == "I don't have enough information."


def test_debug_retrieval_returns_matches_without_generation(monkeypatch):
    """ Verify the debug retrieval returns matches without generation behavior and its expected result. """
    doc = SimpleNamespace(page_content="VPN", metadata={"source": "it"})
    monkeypatch.setattr(rag, "retrieve_knowledge", lambda *_a, **_k: [(doc, 0.01, 0.2, 0.3)])
    monkeypatch.setattr(rag.vector_db._collection, "count", lambda: 8)
    result = rag.debug_retrieval("vpn", k=1)
    assert result["collection_count"] == 8
    assert result["retrieved_count"] == 1
    assert result["matches"][0]["source"] == "it"
