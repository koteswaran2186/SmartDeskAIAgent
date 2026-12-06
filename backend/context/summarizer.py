"""Deterministic, privacy-conscious rolling conversation summarization."""
from __future__ import annotations

import re
from typing import Any


def _clean(value: Any, limit: int = 500) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def summarize_turns(existing_summary: str, turns: list[dict[str, Any]], max_chars: int = 3500) -> str:
    """Create a bounded extractive summary; never invent facts or call an LLM."""
    lines: list[str] = []
    if existing_summary.strip():
        lines.append(existing_summary.strip())
    for turn in turns:
        role = str(turn.get("role", "")).lower()
        if role not in {"user", "assistant"}:
            continue
        content = _clean(turn.get("content"), 420)
        if content:
            label = "Employee" if role == "user" else "SmartDesk"
            lines.append(f"{label}: {content}")
    # Keep the newest useful facts when the summary reaches its bound.
    result = "\n".join(lines)
    if len(result) > max_chars:
        result = "[Earlier conversation details summarized/truncated]\n" + result[-(max_chars - 55):]
    return result
