"""Jira Cloud REST API integration for SmartDesk support tickets."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

# Load the project-root .env regardless of the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _jira_headers(session: dict) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {session['access_token']}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _resolve_issue_type(session: dict, project: str) -> dict[str, str]:
    """Resolve and validate the configured issue type against this project's create metadata."""
    configured_id = os.getenv("JIRA_ISSUE_TYPE_ID", "").strip()
    configured_name = os.getenv("JIRA_ISSUE_TYPE_NAME", "Task").strip()

    url = (
        f"https://api.atlassian.com/ex/jira/{session['cloud_id']}"
        f"/rest/api/3/issue/createmeta/{project}/issuetypes"
    )
    response = requests.get(url, headers=_jira_headers(session), timeout=30)
    if not response.ok:
        raise RuntimeError(
            "Could not retrieve Jira issue types for project "
            f"'{project}' (HTTP {response.status_code}): {response.text[:500]}"
        )

    issue_types = response.json().get("issueTypes", [])
    if not issue_types:
        raise RuntimeError(
            f"Jira returned no creatable issue types for project '{project}'. "
            "Check the project key and the connected user's Create Issues permission."
        )

    # Prefer an exact ID match when configured; otherwise resolve by exact name.
    selected = None
    if configured_id:
        selected = next((item for item in issue_types if str(item.get("id")) == configured_id), None)
    else:
        selected = next(
            (item for item in issue_types
             if item.get("name", "").casefold() == configured_name.casefold()),
            None,
        )

    if not selected:
        available = ", ".join(
            f"{item.get('name')} (ID: {item.get('id')})" for item in issue_types
        )
        configured = (
            f"ID '{configured_id}'" if configured_id
            else f"name '{configured_name}'"
        )
        raise RuntimeError(
            f"Configured Jira issue type {configured} is not available for project "
            f"'{project}'. Available issue types: {available}. "
            "Set JIRA_ISSUE_TYPE_ID to one of the listed IDs, or remove it and set "
            "JIRA_ISSUE_TYPE_NAME to an available name."
        )

    return {"id": str(selected["id"]), "name": str(selected["name"])}


def create_ticket(
    session: dict,
    *,
    summary: str,
    description: str,
    employee_id: str,
    employee_email: str,
    priority: str = "Medium",
    labels: list[str] | None = None,
) -> dict[str, Any]:
    if not session:
        raise PermissionError(
            "Jira is not connected. Select Connect Jira and authorize your account first."
        )

    summary = (summary or "").strip()
    description = (description or "").strip()
    employee_id = (employee_id or "").strip()
    employee_email = (employee_email or "").strip().lower()
    if not summary or not description or not employee_id or not employee_email:
        raise ValueError("Summary, description, employee ID and employee email are required.")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", employee_email):
        raise ValueError("A valid employee email address is required.")
    if priority not in {"Lowest", "Low", "Medium", "High", "Highest"}:
        raise ValueError("Unsupported priority")

    site_url = session.get("site_url", "").rstrip("/")
    project = os.getenv("JIRA_PROJECT_KEY", "").strip()
    if not project:
        raise RuntimeError("Set JIRA_PROJECT_KEY in the project-root .env file.")

    # Do not assume an issue type ID is portable between Jira sites/projects.
    issue_type = _resolve_issue_type(session, project)

    lines = [f"Employee ID: {employee_id}", f"Employee Email: {employee_email}", "Source: SmartDesk AI", "", description]
    normalized_labels = [
        re.sub(r"\s+", "-", str(label).strip())
        for label in (labels or [])
        if label and str(label).strip()
    ]
    fields = {
        "project": {"key": project},
        "issuetype": {"id": issue_type["id"]},
        "summary": summary[:250],
        "customfield_10044": employee_email,
        "description": {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": line or " "}],
                }
                for line in "\\n".join(lines).splitlines()
            ],
        },
        "labels": normalized_labels,
        "priority": {"name": priority},
    }

    url = (
        f"https://api.atlassian.com/ex/jira/{session['cloud_id']}"
        "/rest/api/3/issue"
    )
    response = requests.post(
        url,
        json={"fields": fields},
        headers=_jira_headers(session),
        timeout=30,
    )
    if not response.ok:
        raise RuntimeError(
            f"Jira returned HTTP {response.status_code}: {response.text[:700]}"
        )

    data = response.json()
    key = data.get("key")
    return {
        "id": data.get("id"),
        "key": key,
        "url": f"{site_url}/browse/{key}" if key else None,
    }
