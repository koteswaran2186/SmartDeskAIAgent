"""Jira Cloud integration for creating and retrieving employee support issues."""
import os
from typing import Any, Dict, List
from urllib.parse import urljoin

import requests
from requests.auth import HTTPBasicAuth
from dotenv import load_dotenv

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=False)

JIRA_BASE_URL = os.getenv("JIRA_BASE_URL", "").rstrip("/")
JIRA_EMAIL = os.getenv("JIRA_EMAIL", "")
JIRA_API_TOKEN = os.getenv("JIRA_API_TOKEN", "")
JIRA_PROJECT_KEY = os.getenv("JIRA_PROJECT_KEY", "KAN")
JIRA_ISSUE_TYPE_ID = os.getenv("JIRA_ISSUE_TYPE_ID", "10008")
# Optional Jira custom field ID, e.g. customfield_10123.
JIRA_EMPLOYEE_EMAIL_FIELD = os.getenv("JIRA_EMPLOYEE_EMAIL_FIELD", "").strip()


def _validate_config():
    missing = [
        name for name, value in {
            "JIRA_BASE_URL": JIRA_BASE_URL,
            "JIRA_EMAIL": JIRA_EMAIL,
            "JIRA_API_TOKEN": JIRA_API_TOKEN,
        }.items() if not value
    ]
    if missing:
        raise RuntimeError("Missing Jira configuration: " + ", ".join(missing))


def _request(method: str, path: str, **kwargs):
    _validate_config()
    url = f"{JIRA_BASE_URL}{path}"
    response = requests.request(
        method,
        url,
        auth=HTTPBasicAuth(JIRA_EMAIL, JIRA_API_TOKEN),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        timeout=30,
        **kwargs,
    )
    response.raise_for_status()
    if response.status_code == 204 or not response.content:
        return {}
    return response.json()


def _adf_description(employee_email: str, description: str) -> dict:
    text = f"Employee email: {employee_email}\n\nIssue description:\n{description}"
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": text}],
            }
        ],
    }


def create_ticket(
    summary: str,
    description: str,
    employee_email: str,
) -> Dict[str, Any]:
    """Create a Jira issue. Call this only after explicit employee confirmation."""
    summary = summary.strip()
    description = description.strip()
    employee_email = employee_email.strip().lower()

    if not summary or not description or not employee_email:
        raise ValueError("summary, description and employee_email are required.")

    fields = {
        "project": {"key": JIRA_PROJECT_KEY},
        "issuetype": {"id": JIRA_ISSUE_TYPE_ID},
        "summary": summary[:250],
        "description": _adf_description(employee_email, description),
    }

    # If configured, store email in a dedicated searchable Jira custom field.
    if JIRA_EMPLOYEE_EMAIL_FIELD:
        fields[JIRA_EMPLOYEE_EMAIL_FIELD] = employee_email

    result = _request("POST", "/rest/api/3/issue", json={"fields": fields})
    return {
        "key": result.get("key"),
        "id": result.get("id"),
        "self": result.get("self"),
    }


def get_employee_tickets(employee_email: str) -> List[dict]:
    """Return issues associated with an employee email.

    Preferred: configure JIRA_EMPLOYEE_EMAIL_FIELD and use that field.
    Fallback: search issue descriptions for the email stored at creation time.
    """
    email = employee_email.strip().lower()
    if not email:
        raise ValueError("employee_email is required.")

    escaped_email = email.replace("\\", "\\\\").replace('"', '\\"')
    if JIRA_EMPLOYEE_EMAIL_FIELD:
        # Jira JQL custom-field identifiers can be used as cf[NNNNN] or field names.
        field_ref = JIRA_EMPLOYEE_EMAIL_FIELD
        if field_ref.startswith("customfield_"):
            field_ref = "cf[" + field_ref.split("_", 1)[1] + "]"
        jql = (
            f'project = "{JIRA_PROJECT_KEY}" AND '
            f'{field_ref} = "{escaped_email}" ORDER BY created DESC'
        )
    else:
        jql = (
            f'project = "{JIRA_PROJECT_KEY}" AND '
            f'description ~ "\\"{escaped_email}\\"" ORDER BY created DESC'
        )

    result = _request(
        "GET",
        "/rest/api/3/search/jql",
        params={
            "jql": jql,
            "fields": "summary,status,created,assignee,reporter",
            "maxResults": 50,
        },
    )

    tickets = []
    for issue in result.get("issues", []):
        fields = issue.get("fields", {})
        status = fields.get("status") or {}
        assignee = fields.get("assignee") or {}
        tickets.append(
            {
                "ticket_id": issue.get("key"),
                "summary": fields.get("summary"),
                "status": status.get("name"),
                "created": fields.get("created"),
                "assignee": assignee.get("displayName"),
            }
        )
    return tickets
