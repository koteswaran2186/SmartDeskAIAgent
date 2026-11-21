"""LangGraph orchestration: grounded RAG first, Jira only after confirmation."""
from __future__ import annotations
from threading import RLock
from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field
from langgraph.graph import END, START, StateGraph
from langchain_core.prompts import ChatPromptTemplate
from backend.config import llm, logger
from backend.rag import ask_knowledge_base
from backend.jira_service import create_ticket, get_ticket_status, get_employee_tickets


Intent = Literal["knowledge", "create_ticket", "ticket_status", "other"]

class TicketDraft(BaseModel):
    summary: str = Field(description="Concise one-line issue title, max about 120 characters")
    description: str = Field(description="Clear factual description of the employee's issue, preserving details from their message")
    category: str = Field(description="One of IT Support, HR, Payroll, Onboarding, General")
    priority: str = Field(description="One of Low, Medium, High; do not exaggerate urgency")

TICKET_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """Prepare a Jira support-ticket preview from the employee message.
Do not invent facts, troubleshooting steps, impact, dates, or employee details.
Use a concise action-oriented summary. The description should faithfully summarize
what the employee reported and include the original message. Infer category only
from the message; use General if unclear. Use Medium priority unless the message
clearly describes a service outage or blocking business-critical issue (High), or
minor inconvenience (Low). Return only the requested structured fields.""",
    ),
    ("human", "Employee message: {message}"),
])

# The prompt template converts the input dictionary into LangChain messages
# before the structured-output model is invoked. Calling llm.with_structured_output
# directly with a dict causes: Invalid input type <class 'dict'>.
ticket_draft_chain = TICKET_PROMPT | llm.with_structured_output(TicketDraft)

# Demo/single-process state. Use Redis/DB with TTL + atomic state transitions for multi-worker production.
_PENDING: dict[str, dict[str, Any]] = {}
_COMPLETED: dict[str, dict[str, Any]] = {}
_TICKET_LOCK = RLock()

class SmartDeskState(TypedDict, total=False):
    conversation_id: str
    message: str
    employee_email: str | None
    intent: Intent
    confirm_ticket: bool | None
    ticket_description_override: str | None
    ticket_fields: dict[str, Any] | None
    jira_session: dict[str, Any] | None
    response: dict[str, Any]
    rag_result: dict[str, Any]


def _preview_payload(conversation_id: str, pending: dict) -> dict:
    return {
        "type": "ticket_confirmation",
        "conversation_id": conversation_id,
        "requires_confirmation": True,
        "ticket_action": "confirm_or_cancel",
        "ticket_preview": {
            "summary": pending["summary"],
            "description": pending["description"],
            "employee_email": pending.get("employee_email"),
            "category": pending.get("category", "General"),
            "priority": pending.get("priority", "Medium"),
            "employee_id": pending.get("employee_id", ""), "labels": pending.get("labels", []),
            "original_query": pending.get("original_query", ""),
        },
        "message": "Please review the ticket details. No Jira ticket has been created. Select Confirm to create it or Cancel to discard the request.",
    }


def _prepare_ticket(conversation_id: str, message: str, employee_email: str | None) -> dict:
    draft: TicketDraft = ticket_draft_chain.invoke({"message": message})
    pending = {
        "summary": draft.summary.strip()[:250],
        "description": draft.description.strip(),
        "category": draft.category.strip() or "General",
        "priority": draft.priority.strip() or "Medium",
        "original_query": message,
        "employee_email": employee_email, "employee_id": "", "labels": [],
    }
    if not pending["summary"] or not pending["description"]:
        raise ValueError("The ticket draft did not contain a summary and description")
    with _TICKET_LOCK:
        _COMPLETED.pop(conversation_id, None)
        _PENDING[conversation_id] = pending
    return _preview_payload(conversation_id, pending)


def _confirmation_node(state: SmartDeskState) -> dict:
    conversation_id = state["conversation_id"]
    with _TICKET_LOCK:
        if conversation_id in _COMPLETED:
            return {"response": _COMPLETED[conversation_id]}
        pending = _PENDING.get(conversation_id)
        if not pending:
            return {"response": {"type": "no_pending_ticket", "message": "There is no pending ticket to confirm. Please submit your question again."}}
        decision = state.get("confirm_ticket")
        if pending.get("creating"):
            return {"response": {"type": "ticket_creation_in_progress", "message": "Your Jira ticket is currently being submitted. Please wait for the result."}}
        email = state.get("employee_email")
        if email:
            pending["employee_email"] = email.strip().lower()
        description_override = (state.get("ticket_description_override") or "").strip()
        supplied_fields = state.get("ticket_fields") or {}
        for field in ("summary", "description", "employee_id", "employee_email", "priority", "labels"):
            if field in supplied_fields and supplied_fields[field] is not None:
                pending[field] = supplied_fields[field]
        if description_override:
            pending["description"] = description_override
        if decision is False:
            _PENDING.pop(conversation_id, None)
            response = {"type": "ticket_cancelled", "requires_confirmation": False, "message": "The ticket request has been cancelled. No Jira ticket was created."}
            _COMPLETED[conversation_id] = response
            return {"response": response}
        if decision is not True:
            return {"response": _preview_payload(conversation_id, pending)}
        if not pending.get("employee_id") or not pending.get("employee_email") or not pending.get("summary") or not pending.get("description"):
            preview = _preview_payload(conversation_id, pending)
            preview["message"] = "Please complete the required ticket fields (employee ID, valid employee email, summary and description) before confirming."
            return {"response": preview}
        import re
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", pending["employee_email"].strip()):
            preview = _preview_payload(conversation_id, pending)
            preview["message"] = "Please enter a valid employee email address before confirming."
            return {"response": preview}
        if not state.get("jira_session"):
            preview = _preview_payload(conversation_id, pending)
            preview["message"] = "Your ticket details are saved. Connect your Jira account, then select Confirm and create Jira ticket again. No ticket has been created."
            return {"response": preview}
        # Reserve the pending record while the network request is in progress to avoid double submissions.
        pending["creating"] = True
    try:
        ticket = create_ticket(
            state.get("jira_session"), summary=pending["summary"],
            description=pending["description"], employee_id=pending["employee_id"],
            employee_email=pending["employee_email"],
            priority=pending.get("priority", "Medium"), labels=pending.get("labels", []),
        )
        response = {
            "type": "ticket_created", "requires_confirmation": False, "ticket": ticket,
            "message": f"Your Jira support ticket {ticket.get('key')} has been created successfully.",
        }
        with _TICKET_LOCK:
            _PENDING.pop(conversation_id, None)
            _COMPLETED[conversation_id] = response
        return {"response": response}
    except Exception as exc:
        logger.exception("Jira ticket creation failed for conversation %s", conversation_id)
        with _TICKET_LOCK:
            if conversation_id in _PENDING:
                _PENDING[conversation_id].pop("creating", None)
        return {"response": {"type": "ticket_creation_error", "requires_confirmation": False,
                             "message": "Jira could not create the ticket. Please check Jira configuration, project permissions and required fields, then try again.",
                             "error": str(exc)[:500]}}


def knowledge_node(state: SmartDeskState) -> dict:
    result = ask_knowledge_base(state["message"])
    if result.get("escalate"):
        response = _prepare_ticket(state["conversation_id"], state["message"], state.get("employee_email"))
        response["sources"] = result.get("sources", [])
        response["retrieved_count"] = result.get("retrieved_count", 0)
        response["retrieval_status"] = result.get("retrieval_status")
    else:
        response = {
            "type": "knowledge_answer", "answer": result["answer"],
            "sources": result.get("sources", []), "retrieved_count": result.get("retrieved_count", 0),
            "retrieval_status": result.get("retrieval_status"),
            "retrieval_strategy": result.get("retrieval_strategy"),
            "generation_status": result.get("generation_status"),
            "answer_generated_by": result.get("answer_generated_by"),
            "answer_generation_method": result.get("answer_generation_method"),
        }
    return {"rag_result": result, "response": response}


def explicit_ticket_node(state: SmartDeskState) -> dict:
    # Explicit user request to create/report an issue also requires preview + confirmation.
    return {"response": _prepare_ticket(state["conversation_id"], state["message"], state.get("employee_email"))}


def ticket_status_node(state: SmartDeskState) -> dict:
    session = state.get("jira_session")
    if not session:
        return {"response": {"type": "ticket_status_error", "message": "Jira is not connected. Select Connect Jira before checking ticket status."}}
    message = state.get("message", "")
    import re
    key_match = re.search(r"\b([A-Z][A-Z0-9]+-\d+)\b", message.upper())
    try:
        if key_match:
            ticket = get_ticket_status(session, key_match.group(1))
            return {"response": {"type": "ticket_status", "lookup": "ticket_key", "tickets": [ticket],
                                  "message": f"Current status of {ticket['key']}: {ticket['status']}."}}
        email = state.get("employee_email")
        if not email:
            email_match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", message, re.IGNORECASE)
            email = email_match.group(0).strip().lower() if email_match else None
        if not email:
            return {"response": {"type": "request_email", "message": "To find tickets by employee, type your work email address in the chat, or include a ticket key such as SD-123."}}
        tickets = get_employee_tickets(session, email)
        return {"response": {"type": "ticket_status", "lookup": "employee_email", "tickets": tickets,
                              "message": (f"Found {len(tickets)} Jira ticket(s) for {email}." if tickets
                                          else f"No Jira tickets were found for {email}.")}}
    except Exception as exc:
        logger.exception("Jira ticket-status lookup failed")
        return {"response": {"type": "ticket_status_error", "message": str(exc)}}


def clarification_node(state: SmartDeskState) -> dict:
    return {"response": {"type": "clarification", "message": "Please ask an HR, IT, payroll, onboarding or company-policy question, or describe a support issue."}}


def route_by_intent(state: SmartDeskState) -> str:
    # Continue a pending ticket flow when the employee supplies an email, even
    # though confirm_ticket remains None. Never rerun RAG for that follow-up.
    if state.get("confirm_ticket") is not None or state.get("conversation_id") in _PENDING:
        return "confirmation"
    return {"knowledge": "knowledge", "create_ticket": "explicit_ticket", "ticket_status": "ticket_status"}.get(state.get("intent", "knowledge"), "other")


def build_smartdesk_graph():
    graph = StateGraph(SmartDeskState)
    graph.add_node("knowledge", knowledge_node)
    graph.add_node("explicit_ticket", explicit_ticket_node)
    graph.add_node("confirmation", _confirmation_node)
    graph.add_node("ticket_status", ticket_status_node)
    graph.add_node("other", clarification_node)
    graph.add_conditional_edges(START, route_by_intent, {
        "knowledge": "knowledge", "explicit_ticket": "explicit_ticket",
        "confirmation": "confirmation", "ticket_status": "ticket_status", "other": "other",
    })
    for node in ("knowledge", "explicit_ticket", "confirmation", "ticket_status", "other"):
        graph.add_edge(node, END)
    return graph.compile()

smartdesk_graph = build_smartdesk_graph()


def run_smartdesk_graph(*, conversation_id: str, message: str, intent: Intent = "knowledge",
                        employee_email: str | None = None, confirm_ticket: bool | None = None,
                        ticket_description_override: str | None = None, ticket_fields: dict | None = None,
                        jira_session: dict | None = None) -> dict:
    message = (message or "").strip()
    if not conversation_id or not message:
        raise ValueError("conversation_id and message are required")
    state: SmartDeskState = {"conversation_id": conversation_id, "message": message,
                             "intent": intent, "employee_email": employee_email,
                             "confirm_ticket": confirm_ticket,
                             "ticket_description_override": ticket_description_override,
                             "ticket_fields": ticket_fields, "jira_session": jira_session}
    result = smartdesk_graph.invoke(state)
    return result.get("response", {"type": "error", "message": "No response was produced."})
