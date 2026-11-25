"""Atlassian OAuth 2.0 (3LO) authentication for Jira Cloud."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path
from threading import RLock
from urllib.parse import urlencode

import requests
from dotenv import load_dotenv
from fastapi import HTTPException, Request
from fastapi.responses import RedirectResponse

# jira_auth.py is in backend/; load the .env from the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=False)
CLIENT_ID = os.getenv("ATLASSIAN_CLIENT_ID", "")
CLIENT_SECRET = os.getenv("ATLASSIAN_CLIENT_SECRET", "")
REDIRECT_URI = os.getenv("ATLASSIAN_REDIRECT_URI", "http://localhost:8000/api/jira/callback")
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")
SCOPES = os.getenv(
    "ATLASSIAN_SCOPES", "read:jira-user read:jira-work write:jira-work offline_access"
)
COOKIE_NAME = "smartdesk_jira_session"
_LOCK = RLock()
_STATES: dict[str, dict] = {}
_SESSIONS: dict[str, dict] = {}


def configured() -> bool:
    return bool(CLIENT_ID and CLIENT_SECRET)


def start_login(request: Request):
    if not configured():
        raise HTTPException(
            503,
            "Configure ATLASSIAN_CLIENT_ID and ATLASSIAN_CLIENT_SECRET in the project-root .env file",
        )
    sid = request.cookies.get(COOKIE_NAME) or secrets.token_urlsafe(32)
    state = secrets.token_urlsafe(32)
    with _LOCK:
        _STATES[state] = {"sid": sid, "created": time.time()}
    params = {
        "audience": "api.atlassian.com",
        "client_id": CLIENT_ID,
        "scope": SCOPES,
        "redirect_uri": REDIRECT_URI,
        "state": state,
        "response_type": "code",
        "prompt": "consent",
    }
    response = RedirectResponse("https://auth.atlassian.com/authorize?" + urlencode(params))
    response.set_cookie(
        COOKIE_NAME, sid, httponly=True, secure=False, samesite="lax", max_age=86400 * 30
    )
    return response


def finish_login(code: str, state: str):
    with _LOCK:
        item = _STATES.pop(state, None)
    if not item or time.time() - item["created"] > 600:
        raise HTTPException(400, "Invalid or expired Jira OAuth state. Please connect again.")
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
    if not resp.ok:
        raise HTTPException(
            502, "Atlassian token exchange failed. Verify OAuth callback and client configuration."
        )
    token = resp.json()
    resources = requests.get(
        "https://api.atlassian.com/oauth/token/accessible-resources",
        headers={"Authorization": f"Bearer {token['access_token']}", "Accept": "application/json"},
        timeout=30,
    )
    if not resources.ok or not resources.json():
        raise HTTPException(
            403,
            "No Jira site is accessible to this Atlassian account. Check Jira access and OAuth scopes.",
        )
    sites = resources.json()
    # Select the first authorized Jira site; UI can be extended for multi-site selection.
    site = next((x for x in sites if "jira" in " ".join(x.get("scopes", [])).lower()), sites[0])
    with _LOCK:
        _SESSIONS[item["sid"]] = {
            "access_token": token["access_token"],
            "refresh_token": token.get("refresh_token"),
            "expires_at": time.time() + int(token.get("expires_in", 3600)),
            "cloud_id": site["id"],
            "site_url": site.get("url", ""),
            "site_name": site.get("name", "Jira"),
        }
    return item["sid"], site


def get_session(request: Request) -> dict | None:
    sid = request.cookies.get(COOKIE_NAME)
    if not sid:
        return None
    with _LOCK:
        session = _SESSIONS.get(sid)
    if not session:
        return None
    if session["expires_at"] < time.time() + 60:
        if not session.get("refresh_token"):
            return None
        r = requests.post(
            "https://auth.atlassian.com/oauth/token",
            json={
                "grant_type": "refresh_token",
                "client_id": CLIENT_ID,
                "client_secret": CLIENT_SECRET,
                "refresh_token": session["refresh_token"],
            },
            timeout=30,
        )
        if not r.ok:
            return None
        data = r.json()
        session.update(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token", session["refresh_token"]),
            expires_at=time.time() + int(data.get("expires_in", 3600)),
        )
    return session


def disconnect(request: Request):
    sid = request.cookies.get(COOKIE_NAME)
    if sid:
        with _LOCK:
            _SESSIONS.pop(sid, None)
    return sid
