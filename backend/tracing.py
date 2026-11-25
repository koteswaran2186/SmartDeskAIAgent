"""LangSmith tracing helpers for SmartDesk.

Trace payloads are deliberately redacted. LangSmith records run structure,
run names, tags, timing, errors and provider usage metadata without storing
employee messages, emails, Jira sessions, ticket descriptions or KB content.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

try:
    from langsmith import traceable as _langsmith_traceable

    LANGSMITH_SDK_AVAILABLE = True
except ImportError:  # Keep SmartDesk operational until the optional SDK is installed.
    _ls_traceable: Any = None
    LANGSMITH_SDK_AVAILABLE = False


def _redacted_inputs(_inputs: Any) -> dict[str, str]:
    return {"payload": "[REDACTED: privacy-safe tracing enabled]"}


def _redacted_outputs(_outputs: Any) -> dict[str, str]:
    return {"payload": "[REDACTED: privacy-safe tracing enabled]"}


def traceable(
    *,
    name: str,
    run_type: Any = "chain",
    tags: list[str] | None = None,
) -> Callable:
    """Create a traceable decorator that never records raw function payloads."""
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
    enabled = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {"1", "true", "yes", "on"}
    return {
        "enabled": enabled and LANGSMITH_SDK_AVAILABLE,
        "configured": bool(os.getenv("LANGSMITH_API_KEY")),
        "sdk_available": LANGSMITH_SDK_AVAILABLE,
        "project": os.getenv("LANGSMITH_PROJECT", ""),
        "payload_redaction": True,
    }
