from __future__ import annotations

import pytest

from backend import long_term_memory as ltm


def test_memory_semantic_scoring_dedup_and_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(ltm, "DB_PATH", tmp_path / "mem.sqlite3")
    ltm.initialize_memory_store()

    with pytest.raises(ValueError):
        ltm._safe_employee_id("   ")

    monkeypatch.setattr(ltm, "_embedding", lambda _text: [1.0, 0.0, 0.0])
    assert ltm.remember_employee_message("emp-1", "Please remember I prefer Slack updates", "c1") == 1
    assert ltm.remember_employee_message("emp-1", "My password is supersecret", "c1") == 0

    hits = ltm.retrieve_employee_memories("emp-1", "completely unrelated words", limit=3)
    assert len(hits) == 1
    assert "Slack updates" in hits[0]["fact"]

    assert ltm.remember_employee_turn("emp-1", "user", "VPN setup?", "c1") is True
    assert ltm.remember_employee_turn("emp-1", "user", "VPN setup?", "c1") is False
    assert ltm.remember_employee_turn("emp-1", "user", "My password is abc", "c1") is False

    assert ltm.remember_employee_query_answer("emp-1", "How do I install VPN?", "Use GlobalProtect.") is True
    assert ltm.remember_employee_query_answer("emp-1", "My password is abc", "nope") is False

    cached = ltm.retrieve_cached_employee_answer("emp-1", "different phrasing altogether")
    assert cached is not None
    assert cached["answer"] == "Use GlobalProtect."

    assert ltm.delete_employee_memory("emp-1") >= 3

def test_memory_embedding_fallback_bad_vector_and_single_delete(tmp_path, monkeypatch):
    import backend.config as cfg

    monkeypatch.setattr(ltm, "DB_PATH", tmp_path / "mem2.sqlite3")
    ltm.initialize_memory_store()

    monkeypatch.setattr(cfg, "embeddings", type("E", (), {"embed_query": lambda _s, _t: [0.5, 0.5]})())
    assert ltm._embedding("hello") == [0.5, 0.5]

    monkeypatch.setattr(cfg, "embeddings", type("E", (), {"embed_query": lambda _s, _t: (_ for _ in ()).throw(RuntimeError("api"))})())
    assert ltm._embedding("hello") is None

    monkeypatch.setattr(ltm, "_embedding", lambda _t: [1.0, 0.0])
    ltm.remember_employee_message("emp-2", "Please remember I prefer morning calls", "c1")
    ltm.remember_employee_query_answer("emp-2", "How do I book leave?", "Use Workday.")

    with ltm._connect() as conn:
        conn.execute("UPDATE employee_memories SET embedding_json='not-json' WHERE employee_id='emp-2'")
        conn.execute("UPDATE employee_query_cache SET embedding_json='not-json' WHERE employee_id='emp-2'")

    assert ltm.retrieve_employee_memories("emp-2", "unrelated", limit=2)
    assert ltm.retrieve_cached_employee_answer("emp-2", "completely different") is None

    items = ltm.list_employee_memories("emp-2")
    assert ltm.delete_employee_memory("emp-2", items[0]["id"]) == 1

