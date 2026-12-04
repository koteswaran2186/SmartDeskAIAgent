"""Atlassian OAuth 2.0 (3LO) authentication for Jira Cloud."""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from urllib.parse import urlencode

import requests
from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv
from fastapi import HTTPException, Request
from fastapi.responses import RedirectResponse

from backend.session_store import session_store
from backend.config import get_logger

logger = get_logger("jira_auth")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

CLIENT_ID = os.getenv("ATLASSIAN_CLIENT_ID", "").strip()
CLIENT_SECRET = os.getenv("ATLASSIAN_CLIENT_SECRET", "").strip()
REDIRECT_URI = os.getenv(
    "ATLASSIAN_REDIRECT_URI", "http://localhost:8000/api/jira/callback"
).strip()
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173").rstrip("/")
SCOPES = os.getenv(
    "ATLASSIAN_SCOPES", "read:jira-user read:jira-work write:jira-work offline_access"
).strip()
COOKIE_NAME = "smartdesk_jira_session"
OAUTH_STATE_TTL = int(os.getenv("JIRA_OAUTH_STATE_TTL_SECONDS", "600"))
COOKIE_TTL = int(os.getenv("JIRA_AUTH_SESSION_TTL_SECONDS", str(30 * 24 * 60 * 60)))
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "true" if os.getenv("APP_ENV", "development").lower() == "production" else "false").strip().lower() in {"1", "true", "yes", "on"}


def configured() -> bool:
    """ Implement the configured operation used by this module. """
    return bool(CLIENT_ID and CLIENT_SECRET)


def _fernet() -> Fernet:
    """ Internal helper that supports the fernet operation. """
    key = os.getenv("JIRA_TOKEN_ENCRYPTION_KEY", "").strip()
    if not key:
        raise HTTPException(
            status_code=503,
            detail="Jira token encryption is not configured. Set JIRA_TOKEN_ENCRYPTION_KEY in the project-root .env file.",
        )
    try:
        return Fernet(key.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="JIRA_TOKEN_ENCRYPTION_KEY is invalid. Generate a valid Fernet key and restart SmartDesk.",
        ) from exc


def _encrypt_session(session: dict) -> str:
    """ Internal helper that supports the encrypt session operation. """
    logger.info("Inside of _encrypt_session")
    return _fernet().encrypt(json.dumps(session, separators=(",", ":")).encode()).decode()


def _decrypt_session(value: str) -> dict:
    """ Internal helper that supports the decrypt session operation. """
    logger.info("Inside of _decrypt_session")
    try:
        decoded = _fernet().decrypt(value.encode()).decode()
        result = json.loads(decoded)
        if not isinstance(result, dict):
            raise ValueError("Stored Jira session is not an object")
        return result
    except (InvalidToken, ValueError, json.JSONDecodeError) as exc:
        logger.exception("Unable to decrypt/parse Jira OAuth session")
        raise HTTPException(
            status_code=503,
            detail="The stored Jira session cannot be read. Please disconnect and reconnect Jira.",
        ) from exc


def _redis_unavailable(exc: Exception) -> HTTPException:
    """ Internal helper that supports the redis unavailable operation. """
    logger.info("Inside of _redis_unavailable")
    logger.exception("Redis operation failed during Jira authentication")
    return HTTPException(
        status_code=503,
        detail="Jira authentication storage is temporarily unavailable. Please try again shortly.",
        headers={"Retry-After": "3"},
    )


def start_login(request: Request, employee_identity: str) -> RedirectResponse:
    """ Begin the Atlassian OAuth authorization flow and persist the state needed to validate the callback. """
    logger.info("Inside of start_login")
    if not configured():
        raise HTTPException(
            503,
            "Configure ATLASSIAN_CLIENT_ID and ATLASSIAN_CLIENT_SECRET in the project-root .env file",
        )
    # Fail before redirecting if encryption or Redis is not configured/available.
    _fernet()
    employee_identity = (employee_identity or "").strip().lower()
    if not employee_identity:
        raise HTTPException(401, "Authenticated employee identity is required to connect Jira.")
    sid = request.cookies.get(COOKIE_NAME) or secrets.token_urlsafe(32)
    # Never reuse a browser Jira session owned by a different employee.
    existing = _load_session(sid) if request.cookies.get(COOKIE_NAME) else None
    if existing and existing.get("employee_identity") != employee_identity:
        # Revoke the old browser-bound session before issuing a new employee SID.
        try:
            session_store.delete_jira_session(sid)
        except Exception as exc:
            raise _redis_unavailable(exc) from exc
        sid = secrets.token_urlsafe(32)
    state = secrets.token_urlsafe(32)
    try:
        session_store.ping()
        session_store.set_jira_oauth_state(
            state, {"sid": sid, "employee_identity": employee_identity, "created_at": time.time()}, OAUTH_STATE_TTL
        )
    except Exception as exc:
        raise _redis_unavailable(exc) from exc

    params = {
        "audience": "api.atlassian.com",
        "client_id": CLIENT_ID,
        "scope": SCOPES,
        "redirect_uri": REDIRECT_URI,
        "state": state,
        "response_type": "code",
        "prompt": "consent",
    }
    response = RedirectResponse(
        "https://auth.atlassian.com/authorize?" + urlencode(params), status_code=302
    )
    response.set_cookie(
        COOKIE_NAME,
        sid,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=COOKIE_TTL,
        path="/",
    )
    return response


def finish_login(code: str, state: str, request: Request, employee_identity: str) -> tuple[str, dict]:
    """ Validate the OAuth callback and exchange the authorization code for a Jira access/refresh-token session. """
    logger.info("Inside of finish_login")
    if not code or not state:
        raise HTTPException(400, "Atlassian did not return an authorization code and state.")
    try:
        item = session_store.consume_jira_oauth_state(state)
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
    if not item or time.time() - float(item.get("created_at", 0)) > OAUTH_STATE_TTL:
        raise HTTPException(
            400, "Invalid, expired or already-used Jira OAuth state. Please connect again."
        )
    employee_identity = (employee_identity or "").strip().lower()
    if not employee_identity or not secrets.compare_digest(
        employee_identity, str(item.get("employee_identity", "" )).lower()
    ):
        raise HTTPException(403, "Jira OAuth state belongs to a different employee account.")
    # Bind the one-time state to both the browser and authenticated employee.
    browser_sid = request.cookies.get(COOKIE_NAME)
    if not browser_sid or not secrets.compare_digest(browser_sid, str(item.get("sid", ""))):
        raise HTTPException(400, "Jira OAuth session validation failed. Please connect Jira again.")

    try:
        resp = requests.post(
            "https://auth.atlassian.com/oauth/token",
            json={
                "grant_type": "authorization_code",
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "code": code,
                "redirect_uri": REDIRECT_URI,
            },
            headers={"Accept": "application/json"},
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.exception("Atlassian authorization-code exchange failed")
        raise HTTPException(
            502, "Could not contact Atlassian to complete Jira authorization."
        ) from exc
    if not resp.ok:
        logger.error(
            "Atlassian token exchange returned HTTP %s: %s", resp.status_code, resp.text[:300]
        )
        raise HTTPException(
            502, "Atlassian token exchange failed. Verify OAuth callback and client configuration."
        )

    token = resp.json()
    if not token.get("access_token"):
        raise HTTPException(502, "Atlassian returned an incomplete token response.")
    if not token.get("refresh_token"):
        raise HTTPException(
            502,
            "Atlassian did not return a refresh token. Confirm offline_access is enabled in the app scopes and reconnect Jira.",
        )
    try:
        resources = requests.get(
            "https://api.atlassian.com/oauth/token/accessible-resources",
            headers={
                "Authorization": f"Bearer {token['access_token']}",
                "Accept": "application/json",
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        logger.exception("Unable to retrieve accessible Jira resources")
        raise HTTPException(
            502, "Could not retrieve the Jira sites authorized for this account."
        ) from exc
    if not resources.ok or not resources.json():
        raise HTTPException(403, "No Jira site is accessible. Check Jira access and OAuth scopes.")

    sites = resources.json()
    site = next(
        (
            x
            for x in sites
            if any(
                s.startswith("read:jira") or s.startswith("write:jira") for s in x.get("scopes", [])
            )
        ),
        sites[0],
    )
    if not site.get("id"):
        raise HTTPException(502, "Atlassian did not return a Jira cloud ID for the selected site.")

    session = {
        "access_token": token["access_token"],
        "refresh_token": token.get("refresh_token"),
        "expires_at": time.time() + int(token.get("expires_in", 3600)),
        "cloud_id": site["id"],
        "site_url": site.get("url", ""),
        "site_name": site.get("name", "Jira"),
        "created_at": time.time(),
        "employee_identity": employee_identity,
    }
    sid = item["sid"]
    try:
        session_store.set_jira_session(sid, _encrypt_session(session), COOKIE_TTL)
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
    return sid, site


def _load_session(sid: str) -> dict | None:
    """ Internal helper that supports the load session operation. """
    logger.info("Inside of _load_session")
    try:
        encrypted = session_store.get_jira_session(sid)
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
    return _decrypt_session(encrypted) if encrypted else None


def _refresh_session(sid: str, session: dict) -> dict | None:
    """ Internal helper that supports the refresh session operation. """
    logger.info("Inside of _refresh_session")
    # Lock + reload prevents concurrent workers from reusing a rotated refresh token.
    try:
        lock = session_store.jira_refresh_lock(sid)
        acquired = lock.acquire()
    except Exception as exc:
        raise _redis_unavailable(exc) from exc
    if not acquired:
        # Another worker may be refreshing. Re-read once after its lock window.
        latest = _load_session(sid)
        if latest and latest.get("expires_at", 0) >= time.time() + 60:
            return latest
        raise HTTPException(503, "Jira token refresh is busy. Please retry shortly.")

    try:
        latest = _load_session(sid)
        if not latest:
            return None
        if float(latest.get("expires_at", 0)) >= time.time() + 60:
            return latest
        refresh_token = latest.get("refresh_token")
        if not refresh_token:
            session_store.delete_jira_session(sid)
            return None
        try:
            response = requests.post(
                "https://auth.atlassian.com/oauth/token",
                json={
                    "grant_type": "refresh_token",
                    "client_id": CLIENT_ID,
                    "client_secret": CLIENT_SECRET,
                    "refresh_token": refresh_token,
                },
                headers={"Accept": "application/json"},
                timeout=30,
            )
        except requests.RequestException as exc:
            logger.exception("Atlassian refresh request failed")
            raise HTTPException(
                503, "Could not reach Atlassian to refresh Jira access. Please retry."
            ) from exc

        if not response.ok:
            # invalid_grant means the rotating refresh token is revoked/expired.
            try:
                error_code = response.json().get("error")
            except ValueError:
                error_code = None
            if response.status_code in (400, 401, 403) and error_code in (
                "invalid_grant",
                "invalid_token",
            ):
                session_store.delete_jira_session(sid)
                return None
            logger.error(
                "Atlassian refresh returned HTTP %s: %s", response.status_code, response.text[:300]
            )
            raise HTTPException(503, "Jira token refresh failed. Please retry or reconnect Jira.")

        data = response.json()
        if not data.get("access_token"):
            raise HTTPException(502, "Atlassian returned an incomplete refreshed token response.")
        latest.update(
            access_token=data["access_token"],
            # Atlassian rotates refresh tokens. Always persist the newly issued token.
            refresh_token=data.get("refresh_token") or refresh_token,
            expires_at=time.time() + int(data.get("expires_in", 3600)),
            refreshed_at=time.time(),
        )
        try:
            session_store.set_jira_session(sid, _encrypt_session(latest), COOKIE_TTL)
        except Exception as exc:
            raise _redis_unavailable(exc) from exc
        return latest
    finally:
        try:
            lock.release()
        except Exception:
            logger.warning("Jira refresh lock already expired or released")


def get_session(request: Request, employee_identity: str) -> dict | None:
    """ Load a valid Jira OAuth session, refreshing credentials when required by the implementation. """
    logger.info("Inside of get_session")
    sid = request.cookies.get(COOKIE_NAME)
    if not sid:
        return None
    session = _load_session(sid)
    if not session:
        return None
    employee_identity = (employee_identity or "").strip().lower()
    if not employee_identity or not secrets.compare_digest(
        employee_identity, str(session.get("employee_identity", "")).lower()
    ):
        logger.warning("Blocked Jira session access with mismatched employee identity")
        return None
    if float(session.get("expires_at", 0)) < time.time() + 60:
        return _refresh_session(sid, session)
    return session


def disconnect(request: Request, employee_identity: str) -> str | None:
    """ Remove the stored Jira OAuth session for the employee. """
    logger.info("Inside of disconnect")
    sid = request.cookies.get(COOKIE_NAME)
    if sid:
        try:
            identity = (employee_identity or "").strip().lower()
            if not identity:
                raise HTTPException(401, "Authenticated employee identity is required.")
            stored = _load_session(sid)
            if stored:
                owner = str(stored.get("employee_identity", "")).lower()
                if not secrets.compare_digest(owner, identity):
                    raise HTTPException(403, "Cannot disconnect another employee's Jira session.")
            session_store.delete_jira_session(sid)
        except HTTPException:
            raise
        except Exception as exc:
            raise _redis_unavailable(exc) from exc
    return sid
