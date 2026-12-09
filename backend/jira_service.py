"""Jira Cloud REST API integration for SmartDesk support tickets."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from backend.retry import retry_call
from backend.tracing import traceable
from backend.config import get_logger

logger = get_logger("jira_service")


class JiraTicketNotFoundError(LookupError):
    """Raised when a Jira issue is missing or not visible to the connected user."""


# Load the project-root .env regardless of the process working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)
def _employee_email_field() -> str:
    """Return the configured Jira employee-email custom field safely.

    Jira custom fields must use their canonical API name (customfield_12345).
    An empty or malformed value is rejected before creating/searching issues,
    rather than sending an empty field name or silently searching a different field.
    """
    field = os.getenv("JIRA_EMAIL_FIELD", "customfield_10044").strip()
    logger.info(f"Inside of _employee_email_field")
    if not re.fullmatch(r"customfield_\d+", field):
        raise RuntimeError(
            "JIRA_EMAIL_FIELD must be the Jira custom-field API name, "
            "for example customfield_10044. Configure it in the project-root .env file."
        )
    return field


def _employee_email_jql_field() -> str:
    """ Internal helper that supports the employee email jql field operation. """
    field = _employee_email_field()
    logger.info("Inside of _employee_email_jql_field")
    return f"cf[{field.removeprefix('customfield_')}]"


def _jira_read_request(method: str, url: str, **kwargs):
    """Retry idempotent Jira reads/searches on transient failures only."""

    def send():
        """ Implement the send operation used by this module. """
        response = requests.request(method, url, **kwargs)
        logger.info(f"Sending Jira ")
        if response.status_code in {408, 425, 429, 500, 502, 503, 504}:
            error = requests.HTTPError(
                f"Transient Jira HTTP response: {response.status_code}", response=response
            )
            raise error
        return response

    return retry_call(send, name=f"Jira {method.upper()} request", attempts=3)


def _jira_headers(session: dict) -> dict[str, str]:
    """ Internal helper that supports the jira headers operation. """
    logger.info("Inside of _jira_headers")
    access_token = (session or {}).get("access_token")
    if not access_token:
        raise PermissionError("Jira access token is missing. Please reconnect Jira.")
    return {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def _resolve_issue_type(session: dict, project: str) -> dict[str, str]:
    """ Internal helper that supports the resolve issue type operation. """
    logger.info("Inside of _resolve_issue_type")
    """Resolve and validate the configured issue type against this project's create metadata."""
    configured_id = os.getenv("JIRA_ISSUE_TYPE_ID", "").strip()
    configured_name = os.getenv("JIRA_ISSUE_TYPE_NAME", "Task").strip()

    url = (
        f"https://api.atlassian.com/ex/jira/{session['cloud_id']}"
        f"/rest/api/3/issue/createmeta/{project}/issuetypes"
    )
    response = _jira_read_request("GET", url, headers=_jira_headers(session), timeout=30)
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
        selected = next(
            (item for item in issue_types if str(item.get("id")) == configured_id), None
        )
    else:
        selected = next(
            (
                item
                for item in issue_types
                if item.get("name", "").casefold() == configured_name.casefold()
            ),
            None,
        )

    if not selected:
        available = ", ".join(f"{item.get('name')} (ID: {item.get('id')})" for item in issue_types)
        configured = f"ID '{configured_id}'" if configured_id else f"name '{configured_name}'"
        raise RuntimeError(
            f"Configured Jira issue type {configured} is not available for project "
            f"'{project}'. Available issue types: {available}. "
            "Set JIRA_ISSUE_TYPE_ID to one of the listed IDs, or remove it and set "
            "JIRA_ISSUE_TYPE_NAME to an available name."
        )

    return {"id": str(selected["id"]), "name": str(selected["name"])}


@traceable(
    name="Jira Ticket Creation", run_type="tool", tags=["smartdesk", "jira", "ticket-create"]
)
def create_ticket(
    session: dict,
    *,
    summary: str,
    description: str,
    employee_email: str,
    employee_id: str = "",
    priority: str = "Medium",
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """ Create a Jira issue with the supplied summary, description, employee identity, priority, and configured project fields. """
    logger.info("Inside of create_ticket")
    if not session:
        raise PermissionError(
            "Jira is not connected. Select Connect Jira and authorize your account first."
        )

    summary = (summary or "").strip()
    description = (description or "").strip()
    employee_id = (employee_id or "").strip()
    employee_email = (employee_email or "").strip().lower()
    if not summary or not description or not employee_email:
        raise ValueError("Summary, description and employee email are required.")
    email_field = _employee_email_field()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", employee_email):
        raise ValueError("A valid employee email address is required.")
    # The employee-facing UI uses "Critical"; Jira Cloud standard priorities
    # commonly expose the equivalent as "Highest". Normalize at the API boundary.
    priority = {"Critical": "Highest"}.get(str(priority).strip(), str(priority).strip())
    if priority not in {"Lowest", "Low", "Medium", "High", "Highest"}:
        raise ValueError("Unsupported priority. Use Lowest, Low, Medium, High, Highest, or Critical.")

    site_url = session.get("site_url", "").rstrip("/")
    project = os.getenv("JIRA_PROJECT_KEY", "").strip()
    if not project:
        raise RuntimeError("Set JIRA_PROJECT_KEY in the project-root .env file.")

    # Do not assume an issue type ID is portable between Jira sites/projects.
    issue_type = _resolve_issue_type(session, project)

    lines = [
        *([f"Employee ID: {employee_id}"] if employee_id else []),
        f"Employee Email: {employee_email}",
        "Source: SmartDesk AI",
        "",
        description,
    ]
    normalized_labels = [
        re.sub(r"\s+", "-", str(label).strip())
        for label in (labels or [])
        if label and str(label).strip()
    ]
    fields: dict[str, Any] = {
        "project": {"key": project},
        "issuetype": {"id": issue_type["id"]},
        "summary": summary[:250],
        email_field: employee_email,
        "description": {
            "type": "doc",
            "version": 1,
            "content": [
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": line or " "}],
                }
                for line in "\n".join(lines).splitlines()
            ],
        },
        "labels": normalized_labels,
        "priority": {"name": priority},
    }

    url = f"https://api.atlassian.com/ex/jira/{session['cloud_id']}/rest/api/3/issue"
    # Never automatically replay issue creation: a timeout may happen after
    # Jira committed the issue, and a second POST could create a duplicate.
    try:
        response = requests.post(
            url,
            json={"fields": fields},
            headers=_jira_headers(session),
            timeout=30,
        )
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise RuntimeError(
            "Jira did not return a definitive response. The ticket may already have been created. "
            "Check Jira for a matching issue before confirming or submitting again."
        ) from exc
    if not response.ok:
        if response.status_code >= 500:
            raise RuntimeError(
                "Jira returned a server error after the create request. The ticket may already have been created; "
                "check Jira for a matching issue before submitting again. "
                f"HTTP {response.status_code}: {response.text[:500]}"
            )
        raise RuntimeError(f"Jira returned HTTP {response.status_code}: {response.text[:700]}")

    data = response.json()
    key = data.get("key")
    return {
        "id": data.get("id"),
        "key": key,
        "url": f"{site_url}/browse/{key}" if key else None,
    }


def _format_issue(issue: dict[str, Any], site_url: str) -> dict[str, Any]:
    """ Internal helper that supports the format issue operation. """
    fields = issue.get("fields", {}) or {}
    status = fields.get("status") or {}
    priority = fields.get("priority") or {}
    issue_type = fields.get("issuetype") or {}
    assignee = fields.get("assignee") or {}
    key = issue.get("key")
    logger.info("Inside of _format_issue")
    return {
        "id": issue.get("id"),
        "key": key,
        "summary": fields.get("summary"),
        "description": _extract_adf_text(fields.get("description")),
        "status": status.get("name", "Unknown"),
        "status_category": (status.get("statusCategory") or {}).get("name"),
        "priority": priority.get("name"),
        "issue_type": issue_type.get("name"),
        "assignee": assignee.get("displayName") if assignee else None,
        "reporter": (fields.get("reporter") or {}).get("displayName"),
        "employee_email": fields.get(_employee_email_field()),
        "created": fields.get("created"),
        "updated": fields.get("updated"),
        "url": f"{site_url.rstrip('/')}/browse/{key}" if key else None,
    }


@traceable(
    name="Jira Ticket Status Lookup", run_type="tool", tags=["smartdesk", "jira", "ticket-status"]
)
def get_ticket_status(session: dict, issue_key: str) -> dict[str, Any]:
    """Fetch one Jira issue by its key and return its current status and metadata."""
    logger.info("Inside of get_ticket_status")
    if not session:
        raise PermissionError(
            "Jira is not connected. Select Connect Jira and authorize your account first."
        )
    issue_key = (issue_key or "").strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]+-\d+", issue_key):
        raise ValueError("Enter a valid Jira ticket key, for example SD-123.")
    url = f"https://api.atlassian.com/ex/jira/{session['cloud_id']}/rest/api/3/issue/{issue_key}"
    response = _jira_read_request(
        "GET",
        url,
        params={"fields": f"summary,description,status,priority,issuetype,assignee,created,updated,{_employee_email_field()}"},
        headers=_jira_headers(session),
        timeout=30,
    )
    if response.status_code == 404:
        raise ValueError(
            f"Jira ticket {issue_key} was not found or is not visible to the connected account."
        )
    if not response.ok:
        raise RuntimeError(
            f"Jira status lookup failed (HTTP {response.status_code}): {response.text[:500]}"
        )
    return _format_issue(response.json(), session.get("site_url", ""))


def _extract_adf_text(value: Any) -> str:
    """Convert Jira Atlassian Document Format into readable text."""
    #logger.info("Inside of _extract_adf_text")
    if isinstance(value, str):
        return value

    if isinstance(value, list):
        return "\n".join(text for item in value if (text := _extract_adf_text(item)))

    if isinstance(value, dict):
        parts = []

        if value.get("type") == "text":
            return value.get("text", "")

        for child in value.get("content", []):
            text = _extract_adf_text(child)
            if text:
                parts.append(text)

        return "\n".join(parts)

    return ""


@traceable(
    name="Jira Ticket Details and Comments",
    run_type="tool",
    tags=["smartdesk", "jira", "ticket-details"],
)
def get_ticket_details(session: dict, issue_key: str) -> dict[str, Any]:
    """Retrieve complete Jira ticket details and support-team comments."""

    if not session:
        raise PermissionError("Jira is not connected.")
    logger.info("Inside of get_ticket_details")
    issue_key = (issue_key or "").strip().upper()

    if not re.fullmatch(r"[A-Z][A-Z0-9]+-\d+", issue_key):
        raise ValueError("Enter a valid Jira ticket key, e.g. SD-123.")

    base_url = f"https://api.atlassian.com/ex/jira/{session['cloud_id']}"

    headers = _jira_headers(session)

    # Retrieve ticket information.
    issue_url = f"{base_url}/rest/api/3/issue/{issue_key}"

    response = _jira_read_request(
        "GET",
        issue_url,
        params={
            "fields": (
                f"summary,description,status,priority,issuetype,assignee,reporter,created,updated,resolutiondate,labels,{_employee_email_field()}"
            )
        },
        headers=headers,
        timeout=30,
    )

    # Jira may return either 404 (missing/hidden issue) or 403 (no permission).
    # Treat both identically so the application never discloses issue visibility.
    if response.status_code in {403, 404}:
        raise JiraTicketNotFoundError("No ticket found")

    if not response.ok:
        raise RuntimeError(f"Jira ticket retrieval failed: {response.text[:500]}")

    issue = response.json()
    fields = issue.get("fields", {}) or {}

    ticket = _format_issue(issue, session.get("site_url", ""))

    ticket["description"] = _extract_adf_text(fields.get("description"))

    ticket["resolved"] = fields.get("resolutiondate")
    ticket["labels"] = fields.get("labels", [])

    reporter = fields.get("reporter") or {}
    ticket["reporter"] = reporter.get("displayName")

    # Retrieve comments separately.
    comments_url = f"{base_url}/rest/api/3/issue/{issue_key}/comment"

    comments_response = _jira_read_request(
        "GET",
        comments_url,
        params={"maxResults": 100, "orderBy": "-created"},
        headers=headers,
        timeout=30,
    )

    comments = []

    if comments_response.ok:
        for comment in comments_response.json().get("comments", []):
            author = comment.get("author") or {}

            comments.append(
                {
                    "id": comment.get("id"),
                    "author": author.get("displayName", "Unknown"),
                    "created": comment.get("created"),
                    "body": _extract_adf_text(comment.get("body")),
                    "from_support": (
                        author.get("accountType") == "atlassian"
                        or author.get("accountId") != reporter.get("accountId")
                    ),
                }
            )

        ticket["comments_error"] = None
    else:
        ticket["comments_error"] = (
            f"Unable to retrieve Jira comments: HTTP {comments_response.status_code}"
        )

    ticket["comments"] = comments

    return ticket


def _search_issues_by_jql(
    session: dict,
    jql: str,
    *,
    max_results: int = 100,
) -> list[dict[str, Any]]:
    """Search Jira Cloud using enhanced JQL pagination (nextPageToken)."""
    if not session:
        raise PermissionError(
            "Jira is not connected. Select Connect Jira and authorize your account first."
        )

    url = f"https://api.atlassian.com/ex/jira/{session['cloud_id']}/rest/api/3/search/jql"
    logger.info("Inside of _search_issues_by_jql")
    page_size = 100
    limit = max(1, min(int(max_results), 1000))
    results: list[dict[str, Any]] = []
    next_page_token: str | None = None

    while len(results) < limit:
        body: dict[str, Any] = {
            "jql": jql,
            "maxResults": min(page_size, limit - len(results)),
            "fields": [
                "summary",
                "description",
                "status",
                "priority",
                "issuetype",
                "assignee",
                "reporter",
                "created",
                "updated",
                _employee_email_field(),
            ],
        }
        if next_page_token:
            body["nextPageToken"] = next_page_token

        response = _jira_read_request(
            "POST", url, json=body, headers=_jira_headers(session), timeout=30
        )
        if not response.ok:
            raise RuntimeError(
                "Jira issue search failed. Confirm the connected account has Browse Projects "
                f"permission and the JQL fields are searchable (HTTP {response.status_code}): "
                f"{response.text[:500]}"
            )

        data = response.json()
        page_issues = data.get("issues", []) or []
        results.extend(_format_issue(issue, session.get("site_url", "")) for issue in page_issues)
        next_page_token = data.get("nextPageToken")
        if data.get("isLast") is True or not next_page_token or not page_issues:
            break

    return results[:limit]


@traceable(
    name="Jira Employee Ticket Search",
    run_type="retriever",
    tags=["smartdesk", "jira", "email-ticket-search"],
)
def get_employee_tickets(
    session: dict,
    employee_email: str,
    max_results: int = 1000,
) -> list[dict[str, Any]]:
    """Return the employee's historical Jira tickets, newest created first.

    Jira enhanced search pages are followed until the result set is exhausted
    or the safety cap (max_results, at most 1000) is reached.
    """
    logger.info("Inside of get_employee_tickets")
    employee_email = (employee_email or "").strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", employee_email):
        raise ValueError("A valid employee email address is required to search tickets.")

    # Use the same configured custom field used by ticket creation.
    escaped_email = employee_email.replace("\\", "\\\\").replace('"', '\\"')
    jql = f'{_employee_email_jql_field()} = "{escaped_email}" ORDER BY created DESC'
    return _search_issues_by_jql(session, jql, max_results=max_results)


@traceable(
    name="Jira Issue Description Search",
    run_type="retriever",
    tags=["smartdesk", "jira", "issue-search"],
)
def search_tickets_by_query(
    session: dict,
    query: str,
    max_results: int = 100,
    employee_email: str | None = None,
) -> list[dict[str, Any]]:
    """Find matching issues, strictly scoped to the authenticated employee."""
    query = (query or "").strip()
    if len(query) < 3:
        raise ValueError(
            "Please provide at least three characters describing the issue to search Jira."
        )
    employee_email = (employee_email or "").strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", employee_email):
        raise PermissionError("Authenticated employee identity is required for Jira issue search.")
    # Escape JQL string literals to prevent user text from changing query structure.
    escaped_query = query.replace("\\", "\\\\").replace('"', '\\"')
    escaped_email = employee_email.replace("\\", "\\\\").replace('"', '\\"')
    jql = (
        f'text ~ "{escaped_query}" AND '
        f'{_employee_email_jql_field()} = "{escaped_email}" ORDER BY created DESC'
    )
    return _search_issues_by_jql(session, jql, max_results=max_results)
