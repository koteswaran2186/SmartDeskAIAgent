"""Application-level conversational and task context stored in the existing Redis session."""
from __future__ import annotations

import os
import time
from typing import Any

from backend.context.summarizer import summarize_turns

# Lazy import keeps the context utilities independently testable. The application
# resolves the existing Redis store on first operation; tests may inject a fake.
session_store: Any = None

def _store() -> Any:
    global session_store
    if session_store is None:
        from backend.session_store import session_store as redis_session_store
        session_store = redis_session_store
    return session_store

_CONTEXT_FIELD = "context_management"
_MAX_RECENT_TURNS = max(4, int(os.getenv("SMARTDESK_CONTEXT_MAX_RECENT_TURNS", "12")))
_SUMMARY_MAX_CHARS = max(1000, int(os.getenv("SMARTDESK_CONTEXT_SUMMARY_MAX_CHARS", "3500")))


def _default_context(conversation_id: str) -> dict[str, Any]:
    return {
        "conversation_id": conversation_id,
        "summary": "",
        "recent_turns": [],
        "active_task": "",
        "current_intent": "other",
        "task_status": "idle",
        "collected_information": {},
        "agent_activity": [],
        "last_response_type": None,
        "updated_at": time.time(),
    }


def append_turn_to_record(record: dict[str, Any], role: str, content: str) -> None:
    """Update context inside an existing RedisSessionStore.update transaction."""
    if role not in {"user", "assistant"} or not str(content or "").strip():
        return
    if not isinstance(record.get(_CONTEXT_FIELD), dict):
        # One-time migration for conversations created before this layer existed,
        # and safe recovery if an older/partial context field is malformed.
        legacy_turns = [
            item for item in record.get("messages", [])
            if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
        ]
        context = _default_context("")
        if len(legacy_turns) > _MAX_RECENT_TURNS:
            context["summary"] = summarize_turns(
                "", legacy_turns[:-_MAX_RECENT_TURNS], max_chars=_SUMMARY_MAX_CHARS
            )
        context["recent_turns"] = legacy_turns[-_MAX_RECENT_TURNS:]
        latest_user = next(
            (item for item in reversed(legacy_turns) if item.get("role") == "user"), None
        )
        if latest_user:
            context["active_task"] = str(latest_user.get("content", ""))[:1000]
        record[_CONTEXT_FIELD] = context
    context = record[_CONTEXT_FIELD]
    turns = list(context.get("recent_turns", []))
    text = str(content).strip()[:6000]
    if turns and turns[-1].get("role") == role and turns[-1].get("content") == text:
        return
    turns.append({"role": role, "content": text, "timestamp": time.time()})
    if len(turns) > _MAX_RECENT_TURNS:
        older = turns[:-_MAX_RECENT_TURNS]
        context["summary"] = summarize_turns(context.get("summary", ""), older, max_chars=_SUMMARY_MAX_CHARS)
        turns = turns[-_MAX_RECENT_TURNS:]
    context["recent_turns"] = turns[-_MAX_RECENT_TURNS:]
    if role == "user":
        context["active_task"] = text[:1000]
        context["task_status"] = "in_progress"
    context["updated_at"] = time.time()
    record[_CONTEXT_FIELD] = context


class ContextManager:
    """Manage short-term conversation context without replacing existing memory."""

    def get_context(self, conversation_id: str) -> dict[str, Any]:
        if not conversation_id:
            raise ValueError("conversation_id is required")
        record = _store().get(conversation_id) or {}
        stored = record.get(_CONTEXT_FIELD)
        context = _default_context(conversation_id)
        if isinstance(stored, dict):
            context.update(stored)
        return context

    def update_context(self, conversation_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        if not conversation_id:
            raise ValueError("conversation_id is required")
        allowed = {
            "active_task", "current_intent", "task_status",
            "collected_information", "agent_activity", "last_response_type",
        }
        safe_updates = {key: value for key, value in updates.items() if key in allowed}

        def apply(record: dict[str, Any]) -> dict[str, Any]:
            context = record.get(_CONTEXT_FIELD)
            if not isinstance(context, dict):
                context = _default_context(conversation_id)
            context.update(safe_updates)
            context["updated_at"] = time.time()
            record[_CONTEXT_FIELD] = context
            return record

        record = _store().update(conversation_id, apply)
        return record.get(_CONTEXT_FIELD, _default_context(conversation_id))

    def prompt_context(self, conversation_id: str) -> dict[str, Any]:
        context = self.get_context(conversation_id)
        return {
            "context_summary": str(context.get("summary", ""))[-_SUMMARY_MAX_CHARS:],
            "context_recent_turns": list(context.get("recent_turns", []))[-_MAX_RECENT_TURNS:],
            "active_task": str(context.get("active_task", ""))[:1000],
            "current_intent": context.get("current_intent", "other"),
            "task_status": context.get("task_status", "idle"),
            "collected_information": dict(context.get("collected_information", {})),
        }

    def record_result(
        self,
        conversation_id: str,
        intent: str,
        response: dict[str, Any],
        agent_results: list[dict[str, Any]] | None = None,
    ) -> None:
        response_type = str(response.get("type", "unknown"))
        if response_type == "ticket_confirmation":
            status = "awaiting_confirmation"
        elif response_type == "ticket_created":
            status = "completed"
        elif response_type in {"ticket_cancelled", "ticket_canceled"}:
            status = "cancelled"
        elif response_type in {"error", "ticket_status_error"}:
            status = "needs_attention"
        else:
            status = "answered"
        activity = []
        for item in (agent_results or [])[:8]:
            if not isinstance(item, dict):
                continue
            activity.append({
                "agent": str(item.get("agent", "unknown"))[:80],
                "status": "error" if item.get("error") else "completed",
                "task": str(item.get("task", ""))[:240],
            })
        self.update_context(conversation_id, {
            "current_intent": intent,
            "task_status": status,
            "last_response_type": response_type,
            "agent_activity": activity,
        })

    def clear_context(self, conversation_id: str) -> None:
        """Clear only context-management fields; preserve Jira HITL/session data."""
        def apply(record: dict[str, Any]) -> dict[str, Any]:
            record.pop(_CONTEXT_FIELD, None)
            return record
        _store().update(conversation_id, apply)


context_manager = ContextManager()
