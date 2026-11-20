"""LangGraph orchestration for knowledge-grounded SmartDesk responses.

Scope of this phase:
- Retrieve relevant HR, IT support, onboarding and policy chunks from ChromaDB.
- Use hybrid dense + BM25 retrieval and LLM grounded-answer generation.
- Offer a support ticket only when the retrieved evidence is insufficient.

Ticket creation itself is intentionally not performed in this phase.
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
    """Run hybrid Chroma retrieval followed by grounded LLM generation."""
    result = ask_knowledge_base(state["message"])

    if result.get("escalate"):
        response = {
            "type": "escalation",
            "answer": result.get(
                "answer", "I don't have enough information."
            ),
            "message": (
                "I could not find sufficient supporting information in the HR, "
                "IT Support, onboarding or policy knowledge base. "
                "Would you like me to raise a support ticket?"
            ),
            "requires_confirmation": True,
            "ticket_action": "offer_only",
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
            "retrieval_status": result.get("retrieval_status"),
            "retrieval_strategy": result.get("retrieval_strategy", "hybrid_bm25_dense_rrf"),
            "generation_status": result.get("generation_status"),
            "answer_generated_by": result.get("answer_generated_by"),
            "answer_generation_method": result.get("answer_generation_method"),
        }
    else:
        response = {
            "type": "knowledge_answer",
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
            "retrieval_status": result.get("retrieval_status"),
            "retrieval_strategy": result.get("retrieval_strategy", "hybrid_bm25_dense_rrf"),
            "generation_status": result.get("generation_status"),
            "answer_generated_by": result.get("answer_generated_by"),
            "answer_generation_method": result.get("answer_generation_method"),
        }

    return {"rag_result": result, "response": response}


def create_ticket_node(state: SmartDeskState) -> dict:
    """Out of scope in this phase: do not create a Jira ticket."""
    return {
        "response": {
            "type": "ticket_not_enabled",
            "message": (
                "Support-ticket creation is not enabled in this phase. "
                "The knowledge-base escalation offer is available, but no ticket was created."
            ),
            "requires_confirmation": False,
        }
    }


def ticket_status_node(state: SmartDeskState) -> dict:
    return {
        "response": {
            "type": "ticket_not_enabled",
            "message": "Ticket-status lookup is outside the current implementation scope.",
        }
    }


def clarification_node(state: SmartDeskState) -> dict:
    return {
        "response": {
            "type": "clarification",
            "message": "Please ask an HR, IT Support, onboarding or company-policy question.",
        }
    }


def route_by_intent(state: SmartDeskState) -> str:
    intent = state.get("intent", "knowledge")
    if intent == "knowledge":
        return "knowledge"
    if intent == "create_ticket":
        return "create_ticket"
    if intent == "ticket_status":
        return "ticket_status"
    return "other"


def build_smartdesk_graph():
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
    for node in ("knowledge", "create_ticket", "ticket_status", "other"):
        graph.add_edge(node, END)
    return graph.compile()


smartdesk_graph = build_smartdesk_graph()


def run_smartdesk_graph(
    *,
    conversation_id: str,
    message: str,
    intent: Intent = "knowledge",
    employee_email: str | None = None,
) -> dict:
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
