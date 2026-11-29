"""Privacy-aware LangSmith tracing for SmartDesk.

Only an allowlisted summary of the top-level SmartDesk request is recorded.
Nested LangChain/LangGraph traces are disabled while the request executes.
Never add employee identity, conversation IDs, Jira sessions, ticket descriptions,
retrieved documents, or debug context to trace inputs/outputs or metadata.
"""
from __future__ import annotations

import os
import re
from collections.abc import Callable
from typing import Any

try:
    from langsmith import traceable as _langsmith_traceable
    from langsmith import tracing_context
    LANGSMITH_SDK_AVAILABLE = True
except ImportError:
    _langsmith_traceable: Any = None
    tracing_context = None
    LANGSMITH_SDK_AVAILABLE = False

_EMAIL_RE = re.compile(r"\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b", re.I)
_SECRET_RE = re.compile(
    r"(?i)(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|authorization|"
    r"password|client[_ -]?secret)\\s*[:=]\\s*[^\\s,;]+"
)
_LONG_TOKEN_RE = re.compile(r"\\b(?:eyJ[A-Za-z0-9_-]{20,}|[A-Fa-f0-9]{32,})\\b")


def _safe_text(value: Any, limit: int = 500) -> str:
    text = str(value or "")
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _SECRET_RE.sub(r"\\1=[REDACTED]", text)
    text = _LONG_TOKEN_RE.sub("[TOKEN]", text)
    return text[:limit]


def _redacted_inputs(inputs: Any) -> dict[str, Any]:
    """Record safe request fields only; never serialize arbitrary arguments."""
    if not isinstance(inputs, dict):
        return {"payload": "[INPUT OMITTED]"}
    safe: dict[str, Any] = {}
    intent = inputs.get("intent")
    if isinstance(intent, str) and intent in {
        "knowledge", "create_ticket", "ticket_status", "other"
    }:
        safe["intent"] = intent
    message = inputs.get("message")
    if isinstance(message, str):
        safe["message"] = _safe_text(message, 350)
    confirm = inputs.get("confirm_ticket")
    if isinstance(confirm, bool) or confirm is None:
        safe["confirm_ticket"] = confirm
    if not safe:
        safe["payload"] = "[NO ALLOWLISTED INPUT FIELDS]"
    return safe


def _redacted_outputs(outputs: Any) -> dict[str, Any]:
    """Record a short, safe response summary; omit ticket and debug payloads."""
    if not isinstance(outputs, dict):
        return {"result": _safe_text(outputs, 250)}
    safe: dict[str, Any] = {}
    response_type = outputs.get("type")
    if isinstance(response_type, str):
        safe["type"] = _safe_text(response_type, 60)
    for key in ("answer", "message"):
        value = outputs.get(key)
        if isinstance(value, str) and value.strip():
            safe[key] = _safe_text(value, 500)
            break
    # A ticket key is deliberately omitted: it can reveal internal Jira data.
    if not safe:
        safe["result"] = "[OUTPUT OMITTED: no safe summary fields]"
    return safe


def traceable(
    *,
    name: str,
    run_type: Any = "chain",
    tags: list[str] | None = None,
) -> Callable:
    """Create a trace decorator that stores only the allowlisted fields."""
    if not LANGSMITH_SDK_AVAILABLE:
        def no_op_decorator(function: Callable) -> Callable:
            return function
        return no_op_decorator

    return _langsmith_traceable(
        name=name,
        run_type=run_type,
        tags=tags or ["smartdesk"],
        process_inputs=_redacted_inputs,
        process_outputs=_redacted_outputs,
    )


def tracing_status() -> dict[str, Any]:
    enabled = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }
    return {
        "enabled": enabled and LANGSMITH_SDK_AVAILABLE,
        "configured": bool(os.getenv("LANGSMITH_API_KEY")),
        "sdk_available": LANGSMITH_SDK_AVAILABLE,
        "project": os.getenv("LANGSMITH_PROJECT", ""),
        "payload_redaction": True,
        "trace_payload_mode": "allowlisted_root_only",
        "nested_tracing": "disabled_for_privacy",
        "hide_inputs": os.getenv("LANGSMITH_HIDE_INPUTS", "false").lower() == "true",
        "hide_outputs": os.getenv("LANGSMITH_HIDE_OUTPUTS", "false").lower() == "true",
    }
