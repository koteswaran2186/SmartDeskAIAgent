"""Tests for Redis-backed short-term context management."""
from __future__ import annotations

import copy

import pytest

from backend.context import manager as context_module
from backend.context.manager import ContextManager, append_turn_to_record


class FakeSessionStore:
    def __init__(self):
        self.data = {}

    def get(self, key):
        value = self.data.get(key)
        return copy.deepcopy(value) if value is not None else None

    def update(self, key, updater):
        value = copy.deepcopy(self.data.get(key, {}))
        result = updater(value) or value
        self.data[key] = copy.deepcopy(result)
        return copy.deepcopy(result)


@pytest.fixture
def fake_store(monkeypatch):
    store = FakeSessionStore()
    monkeypatch.setattr(context_module, "session_store", store)
    return store


def test_context_defaults_and_update(fake_store):
    manager = ContextManager()
    initial = manager.get_context("employee:1:chat-1")
    assert initial["recent_turns"] == []
    updated = manager.update_context(
        "employee:1:chat-1",
        {"current_intent": "knowledge", "task_status": "in_progress", "not_allowed": "x"},
    )
    assert updated["current_intent"] == "knowledge"
    assert updated["task_status"] == "in_progress"
    assert "not_allowed" not in updated


def test_append_turns_and_build_prompt_context(fake_store):
    manager = ContextManager()
    fake_store.data["chat"] = {"messages": []}

    def update(record):
        append_turn_to_record(record, "user", "VPN connection times out")
        append_turn_to_record(record, "assistant", "Are you remote?")
        return record

    fake_store.update("chat", update)
    context = manager.prompt_context("chat")
    assert context["active_task"] == "VPN connection times out"
    assert len(context["context_recent_turns"]) == 2
    assert context["task_status"] == "in_progress"


def test_old_turns_are_rolled_into_bounded_summary(fake_store):
    record = {"context_management": {"summary": "", "recent_turns": []}}
    for index in range(18):
        append_turn_to_record(record, "user", f"Employee detail {index}")
    context = record["context_management"]
    assert len(context["recent_turns"]) == 12
    assert "Employee detail 0" in context["summary"]
    assert len(context["summary"]) <= 3500


def test_context_is_isolated_by_conversation(fake_store):
    manager = ContextManager()
    manager.update_context("employee:a:chat", {"active_task": "VPN"})
    manager.update_context("employee:b:chat", {"active_task": "Payroll"})
    assert manager.get_context("employee:a:chat")["active_task"] == "VPN"
    assert manager.get_context("employee:b:chat")["active_task"] == "Payroll"


def test_record_result_tracks_ticket_confirmation_lifecycle(fake_store):
    manager = ContextManager()
    manager.record_result("chat", "create_ticket", {"type": "ticket_confirmation"})
    assert manager.get_context("chat")["task_status"] == "awaiting_confirmation"
    manager.record_result("chat", "create_ticket", {"type": "ticket_created"})
    assert manager.get_context("chat")["task_status"] == "completed"


def test_clear_context_preserves_other_session_fields(fake_store):
    manager = ContextManager()
    fake_store.data["chat"] = {
        "messages": [{"role": "user", "content": "hello"}],
        "pending_ticket": {"summary": "VPN"},
        "context_management": {"summary": "old"},
    }
    manager.clear_context("chat")
    saved = fake_store.get("chat")
    assert "context_management" not in saved
    assert saved["messages"]
    assert saved["pending_ticket"]


def test_invalid_conversation_id_rejected():
    with pytest.raises(ValueError):
        ContextManager().get_context("")


def test_legacy_session_is_migrated_into_context_record():
    record = {
        "messages": [
            {"role": "user", "content": "VPN times out"},
            {"role": "assistant", "content": "Are you remote?"},
        ]
    }
    append_turn_to_record(record, "user", "I am working remotely")
    context = record["context_management"]
    assert len(context["recent_turns"]) == 3
    assert context["active_task"] == "I am working remotely"
    assert context["recent_turns"][0]["content"] == "VPN times out"


def test_malformed_context_record_is_reinitialized():
    record = {"context_management": None, "messages": []}
    append_turn_to_record(record, "user", "Need payroll policy")
    assert record["context_management"]["active_task"] == "Need payroll policy"
