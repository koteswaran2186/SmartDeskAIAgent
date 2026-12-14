from __future__ import annotations

from types import SimpleNamespace
from langchain_core.documents import Document

from backend import rag


def _fake_collection(count: int, docs: list[str], metas: list[dict]):
    return SimpleNamespace(
        count=lambda: count,
        get=lambda include=None: {"documents": docs, "metadatas": metas},
    )


def test_retrieve_empty_and_exhausted_budget(monkeypatch):
    monkeypatch.setattr(rag, "vector_db", SimpleNamespace(_collection=_fake_collection(0, [], [])))
    assert rag.retrieve_knowledge("vpn?") == []

    monkeypatch.setattr(
        rag,
        "vector_db",
        SimpleNamespace(_collection=_fake_collection(2, ["VPN guide"], [{"source": "it.json"}])),
    )
    with rag.retrieval_budget(0):
        assert rag.retrieve_knowledge("vpn?") == []

def test_retrieve_dense_fallbacks_bm25_rrf_and_debug(monkeypatch):
    rag.invalidate_bm25_cache()
    doc1 = Document(
        page_content="Reset GlobalProtect VPN client",
        metadata={"source": "it.json", "record_id": "1", "domain": "it", "source_group": "it_support"},
    )
    doc2 = Document(
        page_content="Compensatory off policy rules",
        metadata={"source": "hr.json", "record_id": "2", "domain": "hr", "source_group": "hr_policy"},
    )

    class FallbackVectorDB:
        _collection = _fake_collection(
            2,
            [doc1.page_content, doc2.page_content],
            [doc1.metadata, doc2.metadata],
        )

        def similarity_search_with_relevance_scores(self, _q, k=3, **_kwargs):
            raise RuntimeError("relevance unsupported")

        def similarity_search(self, _q, k=3, **_kwargs):
            return [doc2] if "compensatory" in _q.lower() else [doc1]

    monkeypatch.setattr(rag, "vector_db", FallbackVectorDB())
    monkeypatch.setattr(rag, "retry_call", lambda fn, **_kw: fn())

    matches = rag.retrieve_knowledge("GlobalProtect VPN", k=2)
    assert matches
    assert matches[0][0].page_content == doc1.page_content
    assert matches[0][3] > 0

    dbg = rag.debug_retrieval("compensatory off", k=1)
    assert dbg["collection_count"] == 2
    assert dbg["retrieved_count"] == 1
    assert dbg["matches"][0]["source"] == "hr.json"


def test_retrieve_survives_total_dense_failure_via_bm25(monkeypatch):
    rag.invalidate_bm25_cache()

    class BrokenDenseDB:
        _collection = _fake_collection(
            1,
            ["Payroll cutoff is the 25th"],
            [{"source": "payroll.json", "domain": "hr", "source_group": "payroll_compensation"}],
        )

        def similarity_search_with_relevance_scores(self, _q, k=3, **_kwargs):
            raise RuntimeError("dense down")

        def similarity_search(self, _q, k=3, **_kwargs):
            raise RuntimeError("similarity down")

    monkeypatch.setattr(rag, "vector_db", BrokenDenseDB())
    monkeypatch.setattr(rag, "retry_call", lambda fn, **_kw: fn())

    matches = rag.retrieve_knowledge("payroll cutoff", k=1)
    assert len(matches) == 1
    assert matches[0][2] == 0.0
    assert matches[0][3] > 0
