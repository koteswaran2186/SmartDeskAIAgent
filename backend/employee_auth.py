"""Employee username/password authentication with Redis-backed sessions.

Employee accounts are configured using SMARTDESK_EMPLOYEE_USERS_JSON. Passwords
are PBKDF2-SHA256 hashes; use `python -m backend.employee_auth --hash` to create
one. Raw passwords are never stored in Redis.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import HTTPException, Request, Response

from backend.config import get_logger
from backend.session_store import session_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

COOKIE_NAME = os.getenv("SMARTDESK_EMPLOYEE_COOKIE_NAME", "smartdesk_employee_session")
COOKIE_TTL = int(os.getenv("SMARTDESK_EMPLOYEE_SESSION_TTL_SECONDS", "28800"))
COOKIE_SECURE = os.getenv("SMARTDESK_COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes", "on"}
SESSION_PREFIX = os.getenv("SMARTDESK_EMPLOYEE_SESSION_PREFIX", "smartdesk:employee:auth:")
HASH_ITERATIONS = 310_000
LOGIN_FAILURE_LIMIT = int(os.getenv("SMARTDESK_LOGIN_FAILURE_LIMIT", "8"))
LOGIN_FAILURE_WINDOW_SECONDS = int(os.getenv("SMARTDESK_LOGIN_FAILURE_WINDOW_SECONDS", "900"))

logger = get_logger("employee_auth")

def hash_password(password: str, *, salt: bytes | None = None, iterations: int = HASH_ITERATIONS) -> str:
    """ Implement the hash password operation used by this module. """
    logger.info("Inside of hash_password")
    if len(password) < 10:
        raise ValueError("Employee passwords must be at least 10 characters long.")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return "pbkdf2_sha256${}${}${}".format(
        iterations,
        base64.urlsafe_b64encode(salt).decode().rstrip("="),
        base64.urlsafe_b64encode(digest).decode().rstrip("="),
    )


def verify_password(password: str, encoded: str) -> bool:
    """ Implement the verify password operation used by this module. """
    logger.info("Inside of verify_password")
    try:
        algorithm, iterations, salt_text, digest_text = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        salt = base64.urlsafe_b64decode(salt_text + "=" * (-len(salt_text) % 4))
        expected = base64.urlsafe_b64decode(digest_text + "=" * (-len(digest_text) % 4))
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iterations))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _employee_records() -> dict[str, dict[str, Any]]:
    """ Internal helper that supports the employee records operation. """
    logger.info("Inside of _employee_records")
    raw = os.getenv("SMARTDESK_EMPLOYEE_USERS_JSON", "").strip()
    if not raw:
        return {}
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("SMARTDESK_EMPLOYEE_USERS_JSON must contain valid JSON.") from exc
    if not isinstance(records, list):
        raise RuntimeError("SMARTDESK_EMPLOYEE_USERS_JSON must be a JSON array.")
    users: dict[str, dict[str, Any]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        username = str(item.get("username", "")).strip().casefold()
        email = str(item.get("email", "")).strip().casefold()
        password_hash = str(item.get("password_hash", "")).strip()
        if username and email and password_hash.startswith("pbkdf2_sha256$"):
            users[username] = {
                "username": username,
                "email": email,
                "employee_id": str(item.get("employee_id", "")).strip(),
                "display_name": str(item.get("display_name", username)).strip(),
                "password_hash": password_hash,
            }
    return users


def _session_key(token: str) -> str:
    """ Internal helper that supports the session key operation. """
    logger.info("Inside of _session_key")
    return SESSION_PREFIX + hashlib.sha256(token.encode("utf-8")).hexdigest()


def _failure_key(username: str) -> str:
    """ Internal helper that supports the failure key operation. """
    logger.info("Inside of _failure_key")
    safe_id = hashlib.sha256(username.strip().casefold().encode("utf-8")).hexdigest()
    return "smartdesk:employee:login_failures:" + safe_id


def login_is_rate_limited(username: str) -> bool:
    """ Implement the login is rate limited operation used by this module. """
    logger.info("Inside of login_is_rate_limited")
    count = int(session_store.client.get(_failure_key(username)) or 0)
    return count >= LOGIN_FAILURE_LIMIT


def record_login_failure(username: str) -> None:
    """ Implement the record login failure operation used by this module. """
    logger.info("Inside of record_login_failure")
    key = _failure_key(username)
    count = session_store.client.incr(key)
    if count == 1:
        session_store.client.expire(key, LOGIN_FAILURE_WINDOW_SECONDS)


def clear_login_failures(username: str) -> None:
    """ Implement the clear login failures operation used by this module. """
    logger.info("Inside of clear_login_failures")
    session_store.client.delete(_failure_key(username))


def authenticate(username: str, password: str) -> dict[str, Any] | None:
    """ Validate the supplied employee credentials and return the matching employee record when authentication succeeds. """
    logger.info("Inside of authenticate")
    user = _employee_records().get(username.strip().casefold())
    if not user or not verify_password(password, user["password_hash"]):
        # Perform a dummy PBKDF2 for unknown usernames to reduce timing leakage.
        verify_password(password, hash_password("DummyPassword!123"))
        return None
    return {k: v for k, v in user.items() if k != "password_hash"}


def create_session(user: dict[str, Any]) -> str:
    """ Create and persist an authenticated employee session. """
    logger.info("Inside of create_session")
    token = secrets.token_urlsafe(48)
    session_store.client.set(
        _session_key(token),
        json.dumps({**user, "created_at": time.time()}),
        ex=COOKIE_TTL,
    )
    return token


def get_employee(request: Request) -> dict[str, Any] | None:
    """ Resolve the employee associated with the supplied session token. """
    logger.info("Inside of get_employee")
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    key = _session_key(token)
    raw = session_store.client.get(key)
    if not raw:
        return None
    session_store.client.expire(key, COOKIE_TTL)
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        session_store.client.delete(key)
        return None


def require_employee(request: Request) -> dict[str, Any]:
    """ Require a valid employee session for a protected request. """
    logger.info("Inside of require_employee")
    employee = get_employee(request)
    if not employee:
        raise HTTPException(status_code=401, detail="Please sign in with your employee username and password.")
    return employee


def set_session_cookie(response: Response, token: str) -> None:
    """ Implement the set session cookie operation used by this module. """
    logger.info("Inside of set_session_cookie")
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=COOKIE_TTL,
        path="/",
    )


def clear_session(request: Request, response: Response) -> None:
    """ Implement the clear session operation used by this module. """
    logger.info("Inside of clear_session")
    token = request.cookies.get(COOKIE_NAME)
    if token:
        session_store.client.delete(_session_key(token))
    response.delete_cookie(COOKIE_NAME, httponly=True, secure=COOKIE_SECURE, samesite="lax", path="/")


if __name__ == "__main__":
    import getpass
    password = getpass.getpass("New employee password (10+ characters): ")
    print(hash_password(password))
