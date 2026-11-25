"""LangChain tool adapters used by SmartDesk specialist agents.

Ticket creation remains confirmation-gated in agent_service.py. These tools
expose read/search operations and Jira lookup without bypassing that workflow.
"""

from __future__ import annotations

from langchain_core.tools import tool

from backend.config import get_logger
from backend.jira_service import get_employee_tickets, get_ticket_details
from backend.rag import ask_knowledge_base

logger = get_logger("backend.tools")


@tool
def search_employee_knowledge(question: str) -> str:
    """Search the approved HR, IT, payroll and onboarding knowledge base."""
    result = ask_knowledge_base(question)
    if result.get("escalate"):
        return result.get("answer", "I don't have enough information.")
    return result.get("answer", "")


@tool
def lookup_employee_tickets(employee_email: str) -> str:
    """Retrieve Jira support tickets associated with an employee email."""
    tickets = get_employee_tickets(employee_email)
    if not tickets:
        return "No Jira tickets were found for this employee email."
    return "\n".join(
        f"{ticket.get('ticket_id')}: {ticket.get('summary')} | "
        f"Status: {ticket.get('status')} | Created: {ticket.get('created')}"
        for ticket in tickets
    )


def build_jira_ticket_status_tool(session: dict):
    """Build a Jira status/details tool bound to the authenticated user session.

    The OAuth session is deliberately captured server-side rather than exposed
    as a model/tool argument. The agent only supplies the Jira issue key.
    """

    @tool("get_jira_ticket_status")
    def get_jira_ticket_status(issue_key: str) -> dict:
        """Get the latest Jira ticket status, assignee, priority, dates, description and comments by issue key (for example SD-123)."""
        return get_ticket_details(session, issue_key)

    return get_jira_ticket_status


__all__ = ["search_employee_knowledge", "lookup_employee_tickets", "build_jira_ticket_status_tool"]
