"""Simple stateful employee-support agent: RAG, ticket creation, ticket status."""
from typing import Dict, Optional
from pydantic import BaseModel, Field

from backend.config import llm, logger
from backend.rag import ask_knowledge_base
from backend.jira_service import create_ticket, get_employee_tickets


class IntentDecision(BaseModel):
    intent: str = Field(
        description="One of: knowledge, create_ticket, ticket_status, other"
    )
    ticket_summary: Optional[str] = Field(
        default=None, description="Short summary if the user wants a ticket."
    )


INTENT_PROMPT = """Classify the employee's latest message.
Choose exactly one intent:
- knowledge: asks a question about HR, IT, payroll, onboarding, or company policy.
- create_ticket: explicitly asks to report an issue or create/request support.
- ticket_status: asks about an existing ticket, its progress, or status.
- other: greeting, unclear request, or anything else.

Do not decide whether a ticket should be created merely because a knowledge question is unanswerable.
Return a concise ticket_summary when intent is create_ticket.
Message: {message}
"""

intent_chain = llm.with_structured_output(IntentDecision)


# In-memory conversation state is suitable for a single-process demo only.
# Use Redis or a database for multi-worker / production deployment.
PENDING_TICKETS: Dict[str, dict] = {}


def _classify(message: str) -> IntentDecision:
    return intent_chain.invoke(INTENT_PROMPT.format(message=message))


def _ticket_preview(conversation_id: str, pending: dict) -> dict:
    PENDING_TICKETS[conversation_id] = pending
    return {
        "type": "ticket_confirmation",
        "requires_confirmation": True,
        "conversation_id": conversation_id,
        "ticket_preview": {
            "summary": pending["summary"],
            "description": pending["description"],
            "employee_email": pending.get("employee_email"),
        },
        "message": (
            "Please confirm whether I should create this Jira support ticket. "
            "No ticket has been created yet."
        ),
    }


def handle_employee_message(
    conversation_id: str,
    message: str,
    employee_email: Optional[str] = None,
    confirm_ticket: Optional[bool] = None,
    intent_override: Optional[str] = None,
) -> dict:
    message = message.strip()
    if not conversation_id or not message:
        raise ValueError("conversation_id and message are required.")

    pending = PENDING_TICKETS.get(conversation_id)

    # Continue an existing ticket workflow before classifying the new message.
    if pending:
        if confirm_ticket is True:
            email = employee_email or pending.get("employee_email")
            if not email:
                pending["awaiting_email"] = True
                return {
                    "type": "request_email",
                    "message": "Please provide your employee email before ticket creation.",
                }
            pending["employee_email"] = email
            created = create_ticket(
                summary=pending["summary"],
                description=pending["description"],
                employee_email=email,
            )
            PENDING_TICKETS.pop(conversation_id, None)
            return {
                "type": "ticket_created",
                "ticket": created,
                "message": f"Your support ticket {created.get('key')} has been created.",
            }

        if confirm_ticket is False:
            PENDING_TICKETS.pop(conversation_id, None)
            return {
                "type": "ticket_cancelled",
                "message": "Okay. I have not created a ticket.",
            }

        # The employee may provide email in a follow-up message.
        if pending.get("awaiting_email") and employee_email:
            pending["employee_email"] = employee_email
            pending["awaiting_email"] = False
            return _ticket_preview(conversation_id, pending)

        if pending.get("awaiting_email") and "@" in message:
            pending["employee_email"] = message.strip()
            pending["awaiting_email"] = False
            return _ticket_preview(conversation_id, pending)

        return {
            "type": "awaiting_confirmation",
            "requires_confirmation": True,
            "message": "Please confirm or cancel the pending ticket request.",
        }

    # The LangGraph orchestrator may supply a classified intent. Keeping
    # this optional preserves direct use of this service outside the graph.
    allowed_intents = {"knowledge", "create_ticket", "ticket_status", "other"}
    if intent_override is not None and intent_override not in allowed_intents:
        raise ValueError(f"Unsupported intent: {intent_override}")
    decision = _classify(message) if intent_override is None else IntentDecision(
        intent=intent_override,
        ticket_summary=message[:180] if intent_override == "create_ticket" else None,
    )
    intent = decision.intent.lower().strip()

    if intent == "knowledge":
        result = ask_knowledge_base(message)
        if not result["escalate"]:
            return {
                "type": "knowledge_answer",
                "answer": result["answer"],
                "sources": result.get("sources", []),
                "retrieved_count": result.get("retrieved_count", 0),
            }
        pending_data = {
            "summary": f"Knowledge-base escalation: {message[:180]}",
            "description": message,
            "employee_email": employee_email,
            "awaiting_email": not bool(employee_email),
        }
        if not employee_email:
            PENDING_TICKETS[conversation_id] = pending_data
            return {
                "type": "escalation",
                "answer": "I don't have enough information.",
                "message": (
                    "Would you like me to create a support ticket? "
                    "Please provide your employee email if you want to proceed."
                ),
                "requires_confirmation": True,
                "sources": result.get("sources", []),
                "retrieved_count": result.get("retrieved_count", 0),
            }
        return {
            "type": "escalation",
            "answer": "I don't have enough information.",
            "message": "Would you like me to create a support ticket?",
            "requires_confirmation": True,
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
            "ticket_preview": {
                "summary": pending_data["summary"],
                "description": pending_data["description"],
                "employee_email": employee_email,
            },
            "pending_ticket": _store_pending(conversation_id, pending_data),
        }

    if intent == "create_ticket":
        summary = decision.ticket_summary or message[:180]
        pending_data = {
            "summary": summary,
            "description": message,
            "employee_email": employee_email,
            "awaiting_email": not bool(employee_email),
        }
        if not employee_email:
            PENDING_TICKETS[conversation_id] = pending_data
            return {
                "type": "request_email",
                "message": "Please provide your employee email to prepare the ticket.",
            }
        return _ticket_preview(conversation_id, pending_data)

    if intent == "ticket_status":
        if not employee_email:
            return {
                "type": "request_email",
                "message": "Please provide your employee email to look up your tickets.",
            }
        tickets = get_employee_tickets(employee_email)
        return {
            "type": "ticket_status",
            "tickets": tickets,
            "message": (
                f"Found {len(tickets)} ticket(s)."
                if tickets else "I couldn't find tickets associated with that email."
            ),
        }

    return {
        "type": "clarification",
        "message": (
            "I can answer HR/IT knowledge questions, create a support ticket, "
            "or check ticket status. Which would you like to do?"
        ),
    }


def _store_pending(conversation_id: str, pending: dict) -> bool:
    PENDING_TICKETS[conversation_id] = pending
    return True
