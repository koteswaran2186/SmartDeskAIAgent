"""
LangGraph orchestration layer for SmartDesk AI.

Phase 1:
- Routes an explicitly supplied intent to the appropriate graph branch.
- Executes the existing RAG pipeline for knowledge queries.
- Keeps Jira create/status nodes as deliberate placeholders.

Phase 2:
- Add an LLM intent-classification node before route_by_intent.
- Implement ticket creation and ticket-status nodes using jira_service.py.
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.rag import ask_knowledge_base


Intent = Literal["knowledge", "create_ticket", "ticket_status", "other"]


class SmartDeskState(TypedDict, total=False):
    conversation_id: str
    message: str
    employee_email: str | None
    intent: Intent
    response: dict[str, Any]
    rag_result: dict[str, Any]


def knowledge_node(state: SmartDeskState) -> dict:
    """Run the existing ChromaDB + grounded-answer RAG implementation."""
    result = ask_knowledge_base(state["message"])

    if result.get("escalate"):
        response = {
            "type": "escalation",
            "answer": result.get(
                "answer",
                "I don't know based on the available knowledge base.",
            ),
            "message": (
                "I could not find sufficient supporting information. "
                "Would you like to raise a support ticket?"
            ),
            "requires_confirmation": True,
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
        }
    else:
        response = {
            "type": "knowledge_answer",
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
        }

    return {"rag_result": result, "response": response}


def create_ticket_node(state: SmartDeskState) -> dict:
    """
    Placeholder for Phase 2.

    Important: this node does NOT call Jira and must not create a ticket.
    Jira creation will be added after email/details collection and explicit HITL.
    """
    return {
        "response": {
            "type": "create_ticket_pending",
            "message": (
                "The create-ticket route is connected in LangGraph. "
                "The Jira collection, preview, confirmation and creation steps "
                "will be implemented in the next phase."
            ),
            "employee_email": state.get("employee_email"),
            "requires_confirmation": False,
        }
    }


def ticket_status_node(state: SmartDeskState) -> dict:
    """Placeholder for Phase 2 Jira status lookup implementation."""
    return {
        "response": {
            "type": "ticket_status_pending",
            "message": (
                "The ticket-status route is connected in LangGraph. "
                "Employee email lookup, ticket listing, selection and comments "
                "will be implemented in the next phase."
            ),
            "employee_email": state.get("employee_email"),
        }
    }


def clarification_node(state: SmartDeskState) -> dict:
    return {
        "response": {
            "type": "clarification",
            "message": (
                "I can answer an HR/IT knowledge question, help raise a support "
                "ticket, or check an existing ticket. Which would you like?"
            ),
        }
    }


def route_by_intent(state: SmartDeskState) -> str:
    intent = state.get("intent", "other")
    if intent == "knowledge":
        return "knowledge"
    if intent == "create_ticket":
        return "create_ticket"
    if intent == "ticket_status":
        return "ticket_status"
    return "other"


def build_smartdesk_graph():
    """Build and compile the SmartDesk conditional-routing graph."""
    graph = StateGraph(SmartDeskState)

    graph.add_node("knowledge", knowledge_node)
    graph.add_node("create_ticket", create_ticket_node)
    graph.add_node("ticket_status", ticket_status_node)
    graph.add_node("other", clarification_node)

    graph.add_conditional_edges(
        START,
        route_by_intent,
        {
            "knowledge": "knowledge",
            "create_ticket": "create_ticket",
            "ticket_status": "ticket_status",
            "other": "other",
        },
    )

    graph.add_edge("knowledge", END)
    graph.add_edge("create_ticket", END)
    graph.add_edge("ticket_status", END)
    graph.add_edge("other", END)
    return graph.compile()


smartdesk_graph = build_smartdesk_graph()


def run_smartdesk_graph(
    *,
    conversation_id: str,
    message: str,
    intent: Intent = "knowledge",
    employee_email: str | None = None,
) -> dict:
    """Invoke the compiled graph and return its response payload."""
    state: SmartDeskState = {
        "conversation_id": conversation_id,
        "message": message.strip(),
        "intent": intent,
        "employee_email": employee_email,
    }
    if not state["message"]:
        raise ValueError("message is required")

    result = smartdesk_graph.invoke(state)
    return result.get("response", {
        "type": "error",
        "message": "The graph completed without producing a response.",
    })
