from __future__ import annotations

import json
import re

from langchain_core.tools import tool

from backend.config import get_logger
from backend.jira_service import (
    JiraTicketNotFoundError,
    get_employee_tickets,
    get_ticket_details,
    search_tickets_by_query,
)
from backend.rag import ask_knowledge_base

logger = get_logger("backend.tools")


@tool
def search_employee_knowledge(question: str) -> str:
    """Search the approved HR, IT, payroll and onboarding knowledge base."""
    logger.info("Inside of search_employee_knowledge")
    result = ask_knowledge_base(question)
    if result.get("escalate"):
        return result.get("answer", "I don't have enough information.")
    return result.get("answer", "")


def build_jira_ticket_status_tool(session: dict, employee_email: str | None = None):
    """Build a Jira status/details tool bound to the authenticated user session.

    The OAuth session is deliberately captured server-side rather than exposed
    as a model/tool argument. The agent only supplies the Jira issue key.
    """

    @tool("get_jira_ticket_status")
    def get_jira_ticket_status(issue_key: str) -> dict:
        """Get the latest Jira ticket status, assignee, priority, dates, description and comments by issue key (for example SD-123)."""
        logger.info("Inside of get_jira_ticket_status")
        try:
            ticket = get_ticket_details(session, issue_key)
        except (JiraTicketNotFoundError, LookupError):
            # Do not reveal whether the issue is missing or hidden by Jira permissions.
            return "No ticket found"
        except ValueError as exc:
            # Older Jira service paths may still raise ValueError for 403/404.
            if re.search(r"not found|not accessible|not visible|404|403", str(exc), re.IGNORECASE):
                return "No ticket found"
            raise
        except Exception as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code in {403, 404}:
                return "No ticket found"
            raise

        owner = str(ticket.get("employee_email") or "").strip().lower()
        if not employee_email or not owner or owner != employee_email.strip().lower():
            # Enforce employee ownership while returning the same neutral response.
            return "No ticket found"
        return ticket

    return get_jira_ticket_status


def build_knowledge_agent_tool(domain: str):
    """Create a domain-scoped RAG tool for an HR/Policy or IT specialist."""
    logger.info("Inside of build_knowledge_agent_tool")
    safe_domain = str(domain or "employee support")[:120]

    @tool(f"search_{'it' if 'IT' in safe_domain.upper() else 'hr_policy'}_knowledge")
    def search_domain_knowledge(question: str) -> str:
        """Search SmartDesk's approved ChromaDB knowledge base for this specialist domain."""
        logger.info("Inside of search_domain_knowledge")
        result = ask_knowledge_base(
            f"Domain: {safe_domain}. Employee question: {question}"
        )

        result["sources"] = result.get("sources", [])[:3]
        result["retrieved_count"] = len(result["sources"])

        return json.dumps(result, ensure_ascii=False, default=str)

    return search_domain_knowledge


def build_jira_agent_tools(session: dict, employee_email: str | None = None):
    """Build Jira lookup tools bound to the authenticated employee's OAuth session."""

    @tool("search_authenticated_jira_tickets")
    def search_jira(query: str) -> str:
        """Search Jira issues visible to the currently authenticated employee's Jira connection."""
        logger.info("Inside of search_jira")
        return str(search_tickets_by_query(session, query, max_results=50, employee_email=employee_email))

    tools = [search_jira, build_jira_ticket_status_tool(session, employee_email)]
    if employee_email:
        @tool("list_authenticated_employee_tickets")
        def list_my_tickets() -> str:
            """List Jira tickets associated with the currently authenticated employee."""
            logger.info("Inside of list_my_tickets")
            return str(get_employee_tickets(session, employee_email, max_results=1000))
        tools.append(list_my_tickets)
    return tools
