"""Atlassian OAuth state binding, encrypted storage and token refresh tests."""
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from cryptography.fernet import Fernet
from fastapi import HTTPException
from starlette.requests import Request

from backend import jira_auth as auth


def request_with_cookie(cookie=None):
    """ Implement the request with cookie operation used by this module. """
    headers = []
    if cookie:
        headers.append((b"cookie", f"{auth.COOKIE_NAME}={cookie}".encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "path": "/", "raw_path": b"/",
             "query_string": b"", "headers": headers, "server": ("test", 80),
             "client": ("test", 1), "root_path": ""}
    return Request(scope)


def setup_auth(monkeypatch):
    """ Implement the setup auth operation used by this module. """
    monkeypatch.setattr(auth, "CLIENT_ID", "client")
    monkeypatch.setattr(auth, "CLIENT_SECRET", "secret")
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", Fernet.generate_key().decode())


def test_configured_fernet_encrypt_and_decrypt(monkeypatch):
    """ Verify the configured fernet encrypt and decrypt behavior and its expected result. """
    setup_auth(monkeypatch)
    assert auth.configured()
    session = {"employee_identity": "alice@example.com", "access_token": "secret-token"}
    encrypted = auth._encrypt_session(session)
    assert encrypted != str(session)
    assert auth._decrypt_session(encrypted) == session
    with pytest.raises(HTTPException) as error:
        auth._decrypt_session("not-a-fernet-token")
    assert error.value.status_code == 503


def test_fernet_missing_and_invalid_key(monkeypatch):
    """ Verify the fernet missing and invalid key behavior and its expected result. """
    monkeypatch.delenv("JIRA_TOKEN_ENCRYPTION_KEY", raising=False)
    with pytest.raises(HTTPException) as error:
        auth._fernet()
    assert error.value.status_code == 503
    monkeypatch.setenv("JIRA_TOKEN_ENCRYPTION_KEY", "not a valid key")
    with pytest.raises(HTTPException):
        auth._fernet()


def test_start_login_checks_configuration_and_binds_state(monkeypatch):
    """ Verify the start login checks configuration and binds state behavior and its expected result. """
    monkeypatch.setattr(auth, "CLIENT_ID", "")
    with pytest.raises(HTTPException) as error:
        auth.start_login(request_with_cookie(), "alice@example.com")
    assert error.value.status_code == 503

    setup_auth(monkeypatch)
    saved = {}
    monkeypatch.setattr(auth.session_store, "ping", lambda: True)
    monkeypatch.setattr(auth.session_store, "set_jira_oauth_state", lambda state, value, ttl: saved.update(state=state, value=value, ttl=ttl))
    result = auth.start_login(request_with_cookie(), " ALICE@EXAMPLE.COM ")
    params = parse_qs(urlparse(result.headers["location"]).query)
    assert params["client_id"] == ["client"]
    assert saved["state"] == params["state"][0]
    assert saved["value"]["employee_identity"] == "alice@example.com"
    assert auth.COOKIE_NAME in result.headers["set-cookie"]


def test_finish_login_rejects_missing_expired_wrong_owner_and_wrong_browser(monkeypatch):
    """ Verify the finish login rejects missing expired wrong owner and wrong browser behavior and its expected result. """
    setup_auth(monkeypatch)
    with pytest.raises(HTTPException) as error:
        auth.finish_login("", "state", request_with_cookie("sid"), "alice@example.com")
    assert error.value.status_code == 400
    monkeypatch.setattr(auth.session_store, "consume_jira_oauth_state", lambda _s: None)
    with pytest.raises(HTTPException):
        auth.finish_login("code", "state", request_with_cookie("sid"), "alice@example.com")
    monkeypatch.setattr(auth.session_store, "consume_jira_oauth_state", lambda _s: {
        "sid": "sid", "employee_identity": "alice@example.com", "created_at": time.time() - auth.OAUTH_STATE_TTL - 1
    })
    with pytest.raises(HTTPException):
        auth.finish_login("code", "state", request_with_cookie("sid"), "alice@example.com")
    monkeypatch.setattr(auth.session_store, "consume_jira_oauth_state", lambda _s: {
        "sid": "sid", "employee_identity": "alice@example.com", "created_at": time.time()
    })
    with pytest.raises(HTTPException) as error:
        auth.finish_login("code", "state", request_with_cookie("sid"), "bob@example.com")
    assert error.value.status_code == 403
    with pytest.raises(HTTPException) as error:
        auth.finish_login("code", "state", request_with_cookie("wrong"), "alice@example.com")
    assert error.value.status_code == 400


def test_finish_login_exchanges_tokens_and_persists_encrypted_session(monkeypatch):
    """ Verify the finish login exchanges tokens and persists encrypted session behavior and its expected result. """
    setup_auth(monkeypatch)
    state = {"sid": "browser-sid", "employee_identity": "alice@example.com", "created_at": time.time()}
    monkeypatch.setattr(auth.session_store, "consume_jira_oauth_state", lambda _s: state)
    responses = iter([
        SimpleNamespace(ok=True, status_code=200, text="", json=lambda: {
            "access_token": "access", "refresh_token": "refresh", "expires_in": 3600
        }),
        SimpleNamespace(ok=True, status_code=200, text="", json=lambda: [
            {"id": "cloud-1", "url": "https://example.atlassian.net", "name": "Example", "scopes": ["read:jira-work"]}
        ]),
    ])
    monkeypatch.setattr(auth.requests, "post", lambda *_a, **_k: next(responses))
    monkeypatch.setattr(auth.requests, "get", lambda *_a, **_k: next(responses))
    saved = {}
    monkeypatch.setattr(auth.session_store, "set_jira_session", lambda sid, value, ttl: saved.update(sid=sid, value=value, ttl=ttl))
    sid, site = auth.finish_login("code", "state", request_with_cookie("browser-sid"), "alice@example.com")
    assert sid == "browser-sid" and site["id"] == "cloud-1"
    assert auth._decrypt_session(saved["value"])["refresh_token"] == "refresh"


def test_get_session_checks_owner_and_refreshes_expiring_session(monkeypatch):
    """ Verify the get session checks owner and refreshes expiring session behavior and its expected result. """
    setup_auth(monkeypatch)
    fresh = {"employee_identity": "alice@example.com", "expires_at": time.time() + 3600}
    monkeypatch.setattr(auth, "_load_session", lambda _sid: fresh)
    assert auth.get_session(request_with_cookie("sid"), "alice@example.com") == fresh
    assert auth.get_session(request_with_cookie("sid"), "bob@example.com") is None
    assert auth.get_session(request_with_cookie(), "alice@example.com") is None
    stale = {"employee_identity": "alice@example.com", "expires_at": 0}
    monkeypatch.setattr(auth, "_load_session", lambda _sid: stale)
    monkeypatch.setattr(auth, "_refresh_session", lambda sid, session: {"access_token": "new"})
    assert auth.get_session(request_with_cookie("sid"), "alice@example.com")["access_token"] == "new"


def test_disconnect_enforces_owner_and_deletes_session(monkeypatch):
    """ Verify the disconnect enforces owner and deletes session behavior and its expected result. """
    setup_auth(monkeypatch)
    monkeypatch.setattr(auth, "_load_session", lambda _sid: {"employee_identity": "alice@example.com"})
    deleted = []
    monkeypatch.setattr(auth.session_store, "delete_jira_session", deleted.append)
    with pytest.raises(HTTPException) as error:
        auth.disconnect(request_with_cookie("sid"), "bob@example.com")
    assert error.value.status_code == 403
    assert auth.disconnect(request_with_cookie("sid"), "alice@example.com") == "sid"
    assert deleted == ["sid"]
    assert auth.disconnect(request_with_cookie(), "alice@example.com") is None
