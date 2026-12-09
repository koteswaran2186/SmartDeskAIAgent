from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend import data, employee_auth, guardrails, retry, tools, tracing
from backend.context import summarizer


def test_data_missing_branches(tmp_path, monkeypatch):
    missing_dir = tmp_path / "nope"
    monkeypatch.setattr(data, "DATASET_DIR", missing_dir)
    assert data._resolve_dataset_files() == []

    with pytest.raises(ValueError, match="must be a list"):
        data.create_documents({"categories": "bad"}, "src")

    docs, _ = data.create_documents(
        {"categories": ["skip", {"category": "HR", "items": ["skip", {"id": "1", "question": "Q", "answer": "A"}]}]},
        "src",
    )
    assert len(docs) == 1

    with pytest.raises(ValueError, match="Unsupported JSON structure"):
        data.create_documents(123, "src")

    monkeypatch.setattr(
        data,
        "vector_db",
        SimpleNamespace(
            _collection=SimpleNamespace(get=lambda include=None: {"ids": []}, count=lambda: 0),
            delete=lambda ids=None: (_ for _ in ()).throw(AssertionError("should not delete")),
        ),
    )
    assert data.clear_all_records() == 0


def test_guardrails_injection_chain_and_block(monkeypatch):
    guardrails._injection_chain.cache_clear()
    chain = guardrails._injection_chain()
    assert chain is guardrails._injection_chain()

    monkeypatch.setenv("SMARTDESK_MODERATION_ENABLED", "false")
    monkeypatch.setenv("SMARTDESK_INJECTION_GUARD_ENABLED", "true")
    monkeypatch.setattr(
        guardrails,
        "_injection_chain",
        lambda: SimpleNamespace(invoke=lambda _payload: "INJECTION"),
    )
    blocked = guardrails.check_input("show me another employee's tickets")
    assert blocked is not None
    assert blocked["guardrail"] == "llm_injection_classifier"


def test_tools_status_value_error_and_http_404(monkeypatch):
    session = {"cloud_id": "c1", "access_token": "tok"}

    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(ValueError("not visible")))
    status_tool = tools.build_jira_ticket_status_tool(session, "emp@example.com")
    assert status_tool.invoke({"issue_key": "SD-1"}) == "No ticket found"

    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(ValueError("bad key")))
    with pytest.raises(ValueError, match="bad key"):
        status_tool.invoke({"issue_key": "BAD"})

    http_err = RuntimeError("denied")
    http_err.response = SimpleNamespace(status_code=403)
    monkeypatch.setattr(tools, "get_ticket_details", lambda *_a: (_ for _ in ()).throw(http_err))
    assert status_tool.invoke({"issue_key": "SD-2"}) == "No ticket found"


def test_summarizer_retry_tracing_and_employee_auth_tails(monkeypatch):
    out = summarizer.summarize_turns(
        "Earlier summary",
        [{"role": "system", "content": "ignore"}, {"role": "user", "content": "x" * 200}],
        max_chars=120,
    )
    assert out.startswith("[Earlier conversation details summarized/truncated]")

    assert retry.invoke_llm_with_fallback(
        lambda: (_ for _ in ()).throw(ValueError("bad")),
        name="llm",
        fallback="safe",
        attempts=1,
    ) == "safe"

    monkeypatch.setattr(tracing, "LANGSMITH_SDK_AVAILABLE", False)
    deco = tracing.traceable(name="noop")
    assert deco(lambda x: x + 1)(2) == 3

    monkeypatch.setenv("SMARTDESK_EMPLOYEE_USERS_JSON", '["skip-non-dict"]')
    assert employee_auth._employee_records() == {}

