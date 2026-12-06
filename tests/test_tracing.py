"""Privacy-focused tracing helper tests."""
from backend import tracing


def test_safe_text_redacts_personal_and_secret_values():
    """ Verify the safe text redacts personal and secret values behavior and its expected result. """
    value = "alice@example.com api_key=abc123 access_token:xyz " + "a" * 40
    safe = tracing._safe_text(value)
    assert "alice@example.com" not in safe
    assert "abc123" not in safe
    assert "xyz" not in safe
    assert "[TOKEN]" in safe
    assert len(tracing._safe_text("x" * 600)) == 500


def test_redacted_inputs_allow_only_known_fields():
    """ Verify the redacted inputs allow only known fields behavior and its expected result. """
    assert tracing._redacted_inputs({"intent": "knowledge", "confirm_ticket": True, "message": "secret"}) == {
        "intent": "knowledge", "confirm_ticket": True
    }
    assert tracing._redacted_inputs({"intent": "unknown", "employee_email": "a@b.com"}) == {
        "payload": "[NO ALLOWLISTED INPUT FIELDS]"
    }
    assert tracing._redacted_inputs("private") == {"payload": "[INPUT OMITTED]"}


def test_redacted_outputs_omit_ticket_details():
    """ Verify the redacted outputs omit ticket details behavior and its expected result. """
    assert tracing._redacted_outputs({"type": "ticket_created", "ticket": {"key": "KAN-1"}}) == {
        "type": "ticket_created"
    }
    assert tracing._redacted_outputs({"ticket": {"key": "KAN-1"}})["result"].startswith("[OUTPUT OMITTED")
    assert "alice@example.com" not in tracing._redacted_outputs("alice@example.com")["result"]


def test_trace_decorator_falls_back_when_sdk_missing(monkeypatch):
    """ Verify the trace decorator falls back when sdk missing behavior and its expected result. """
    monkeypatch.setattr(tracing, "LANGSMITH_SDK_AVAILABLE", False)

    @tracing.traceable(name="test")
    def sample(value):
        """ Implement the sample operation used by this module. """
        return value + 1

    assert sample(2) == 3


def test_tracing_status_is_opt_in(monkeypatch):
    """ Verify the tracing status is opt in behavior and its expected result. """
    monkeypatch.setattr(tracing, "LANGSMITH_SDK_AVAILABLE", False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "secret")
    status = tracing.tracing_status()
    assert status["enabled"] is False
    assert status["configured"] is True
    assert status["payload_redaction"] is True
