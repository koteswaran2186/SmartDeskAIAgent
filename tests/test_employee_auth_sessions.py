"""Employee password, rate-limit, cookie and Redis session tests."""
import json
from starlette.requests import Request
from starlette.responses import Response
import pytest
from fastapi import HTTPException

from backend import employee_auth as auth


class FakeRedis:
    """ Implement the FakeRedis operation used by this module. """
    def __init__(self):
        """ Internal helper that supports the init operation. """
        self.data = {}
        self.ttls = {}

    def get(self, key):
        """ Read a serialized session/checkpoint value from Redis and safely decode it. """
        return self.data.get(key)

    def set(self, key, value, ex=None):
        """ Implement the set operation used by this module. """
        self.data[key] = value
        self.ttls[key] = ex

    def expire(self, key, ttl):
        """ Implement the expire operation used by this module. """
        self.ttls[key] = ttl
        return key in self.data

    def delete(self, key):
        """ Delete a session/checkpoint value from Redis. """
        self.data.pop(key, None)

    def incr(self, key):
        """ Implement the incr operation used by this module. """
        self.data[key] = int(self.data.get(key, 0)) + 1
        return self.data[key]


def request_with_cookie(token=None):
    """ Implement the request with cookie operation used by this module. """
    headers = []
    if token:
        headers.append((b"cookie", f"{auth.COOKIE_NAME}={token}".encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "GET", "scheme": "http", "path": "/", "raw_path": b"/",
             "query_string": b"", "headers": headers, "server": ("test", 80),
             "client": ("test", 1), "root_path": ""}
    return Request(scope)


def setup_redis(monkeypatch):
    """ Implement the setup redis operation used by this module. """
    client = FakeRedis()
    monkeypatch.setattr(auth.session_store, "client", client)
    return client


def test_password_hash_validation_and_malformed_hash():
    """ Verify the password hash validation and malformed hash behavior and its expected result. """
    with pytest.raises(ValueError):
        auth.hash_password("short")
    encoded = auth.hash_password("LongPassword!123", salt=b"0123456789abcdef", iterations=1000)
    assert auth.verify_password("LongPassword!123", encoded)
    assert not auth.verify_password("wrong-password", encoded)
    assert not auth.verify_password("password", "not-a-valid-hash")
    assert not auth.verify_password("password", "pbkdf2_sha1$1000$abc$def")


def test_employee_records_validation_and_normalization(monkeypatch):
    """ Verify the employee records validation and normalization behavior and its expected result. """
    monkeypatch.delenv("SMARTDESK_EMPLOYEE_USERS_JSON", raising=False)
    assert auth._employee_records() == {}
    monkeypatch.setenv("SMARTDESK_EMPLOYEE_USERS_JSON", "not-json")
    with pytest.raises(RuntimeError):
        auth._employee_records()
    monkeypatch.setenv("SMARTDESK_EMPLOYEE_USERS_JSON", "{}")
    with pytest.raises(RuntimeError):
        auth._employee_records()
    hashed = auth.hash_password("LongPassword!123", iterations=1000)
    monkeypatch.setenv("SMARTDESK_EMPLOYEE_USERS_JSON", json.dumps([
        None, {"username": " Alice ", "email": " ALICE@EXAMPLE.COM ",
              "employee_id": " E-1 ", "password_hash": hashed}
    ]))
    assert auth._employee_records()["alice"]["employee_id"] == "E-1"


def test_authentication_success_unknown_user_and_wrong_password(monkeypatch):
    """ Verify the authentication success unknown user and wrong password behavior and its expected result. """
    hashed = auth.hash_password("LongPassword!123", iterations=1000)
    monkeypatch.setenv("SMARTDESK_EMPLOYEE_USERS_JSON", json.dumps([
        {"username": "alice", "email": "alice@example.com", "employee_id": "E1", "password_hash": hashed}
    ]))
    assert auth.authenticate(" ALICE ", "LongPassword!123")["employee_id"] == "E1"
    assert auth.authenticate("alice", "incorrect-password") is None
    assert auth.authenticate("unknown", "incorrect-password") is None


def test_rate_limit_failure_counter_and_clear(monkeypatch):
    """ Verify the rate limit failure counter and clear behavior and its expected result. """
    client = setup_redis(monkeypatch)
    monkeypatch.setattr(auth, "LOGIN_FAILURE_LIMIT", 2)
    assert not auth.login_is_rate_limited("Alice")
    auth.record_login_failure("Alice")
    assert client.ttls[auth._failure_key("alice")] == auth.LOGIN_FAILURE_WINDOW_SECONDS
    auth.record_login_failure("Alice")
    assert auth.login_is_rate_limited("alice")
    auth.clear_login_failures("ALICE")
    assert not auth.login_is_rate_limited("alice")


def test_create_get_require_and_clear_employee_session(monkeypatch):
    """ Verify the create get require and clear employee session behavior and its expected result. """
    client = setup_redis(monkeypatch)
    user = {"username": "alice", "email": "alice@example.com", "employee_id": "E1"}
    token = auth.create_session(user)
    assert json.loads(client.get(auth._session_key(token)))["username"] == "alice"
    assert auth.get_employee(request_with_cookie(token))["email"] == "alice@example.com"
    response = Response()
    auth.set_session_cookie(response, token)
    assert auth.COOKIE_NAME in response.headers["set-cookie"]
    auth.clear_session(request_with_cookie(token), response)
    assert auth.get_employee(request_with_cookie(token)) is None
    with pytest.raises(HTTPException) as error:
        auth.require_employee(request_with_cookie())
    assert error.value.status_code == 401


def test_get_employee_discards_malformed_session(monkeypatch):
    """ Verify the get employee discards malformed session behavior and its expected result. """
    client = setup_redis(monkeypatch)
    token = "bad-token"
    client.set(auth._session_key(token), "not-json")
    assert auth.get_employee(request_with_cookie(token)) is None
    assert auth._session_key(token) not in client.data
