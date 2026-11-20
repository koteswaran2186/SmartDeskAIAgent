"""LangChain tool adapters used by SmartDesk specialist agents.

Ticket creation remains confirmation-gated in agent_service.py. These tools
expose read/search operations and Jira lookup without bypassing that workflow.
"""
from __future__ import annotations

from langchain_core.tools import tool

from backend.config import get_logger
from backend.rag import ask_knowledge_base
from backend.jira_service import get_employee_tickets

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


__all__ = ["search_employee_knowledge", "lookup_employee_tickets"]
