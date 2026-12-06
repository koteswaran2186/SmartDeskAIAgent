"""Automated tests for the behavior and regression coverage of the corresponding SmartDesk component."""

import requests
import pytest
from backend.retry import retry_call, invoke_llm_with_fallback


def test_retry_transient_error_then_success():
    """ Verify the retry transient error then success behavior and its expected result. """
    calls = {"n": 0}
    def operation():
        """ Implement the operation operation used by this module. """
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.Timeout("temporary")
        return "ok"
    assert retry_call(operation, name="test", attempts=3, base_delay=0, max_delay=0) == "ok"
    assert calls["n"] == 3


def test_do_not_retry_non_transient_error():
    """ Verify the do not retry non transient error behavior and its expected result. """
    calls = {"n": 0}
    def operation():
        """ Implement the operation operation used by this module. """
        calls["n"] += 1
        raise ValueError("bad request")
    with pytest.raises(ValueError):
        retry_call(operation, name="test", attempts=3, base_delay=0)
    assert calls["n"] == 1


def test_llm_failure_uses_safe_fallback():
    """ Verify the llm failure uses safe fallback behavior and its expected result. """
    result = invoke_llm_with_fallback(
        lambda: (_ for _ in ()).throw(RuntimeError("provider down")),
        name="LLM", fallback="safe response", attempts=1,
    )
    assert result == "safe response"


def test_retry_caps_attempts_and_honors_retry_after(monkeypatch):
    """ Verify the retry caps attempts and honors retry after behavior and its expected result. """
    from types import SimpleNamespace
    from backend import retry

    sleeps = []
    monkeypatch.setattr(retry.time, "sleep", sleeps.append)
    monkeypatch.setattr(retry.random, "uniform", lambda _a, _b: 0)
    calls = {"n": 0}

    def operation():
        """ Implement the operation operation used by this module. """
        calls["n"] += 1
        error = requests.HTTPError("busy")
        error.response = SimpleNamespace(status_code=429, headers={"Retry-After": "0"})
        raise error

    with pytest.raises(requests.HTTPError):
        retry_call(operation, name="retry-after", attempts=20, base_delay=2)
    assert calls["n"] == 4  # bounded retry count
    assert sleeps == [0, 0, 0]


def test_transient_error_status_code_and_invalid_retry_after(monkeypatch):
    """ Verify the transient error status code and invalid retry after behavior and its expected result. """
    from types import SimpleNamespace
    from backend import retry

    assert retry.is_transient_error(SimpleNamespace(status_code=503))
    error = requests.HTTPError("busy")
    error.response = SimpleNamespace(status_code=400, headers={"Retry-After": "not-a-number"})
    assert not retry.is_transient_error(error)
    monkeypatch.setattr(retry.time, "sleep", lambda _delay: None)
    calls = {"n": 0}

    def operation():
        """ Implement the operation operation used by this module. """
        calls["n"] += 1
        raise requests.Timeout("timeout")

    with pytest.raises(requests.Timeout):
        retry_call(operation, name="bad-retry-after", attempts=2, base_delay=0)
    assert calls["n"] == 2
