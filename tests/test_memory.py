"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

from backend import long_term_memory as memory


def test_employee_question_answer_persists_and_is_isolated(tmp_path, monkeypatch):
    """ Verify the employee question answer persists and is isolated behavior and its expected result. """
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setattr(memory, "_embedding", lambda _text: None)
    memory.initialize_memory_store()
    memory.remember_employee_query_answer("emp-1", "How do I reset VPN?", "Use the VPN portal.")
    found = memory.retrieve_cached_employee_answer("emp-1", "How do I reset VPN?")
    assert found and found["answer"] == "Use the VPN portal."
    assert memory.retrieve_cached_employee_answer("emp-2", "How do I reset VPN?") is None


def test_conversation_history_pairs_are_persisted(tmp_path, monkeypatch):
    """ Verify the conversation history pairs are persisted behavior and its expected result. """
    monkeypatch.setattr(memory, "DB_PATH", tmp_path / "memory.sqlite3")
    monkeypatch.setattr(memory, "_embedding", lambda _text: None)
    memory.initialize_memory_store()
    memory.remember_employee_turn("emp-1", "user", "How do I request leave?", "chat-1")
    memory.remember_employee_turn("emp-1", "assistant", "Submit a leave request in HR portal.", "chat-1")
    history = memory.retrieve_employee_conversation_history("emp-1", "leave", limit=20)
    assert [item["role"] for item in history] == ["user", "assistant"]
    assert history[1]["content"].startswith("Submit a leave")
