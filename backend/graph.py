"""LangGraph orchestration: grounded RAG first, Jira only after confirmation."""

from __future__ import annotations

import os
import re
import time
from threading import RLock
from typing import Any, Literal, TypedDict, cast

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from backend.config import LANGSMITH_PROJECT, llm, logger
from backend.guardrails import check_input
from backend.jira_service import (
    create_ticket,
    get_employee_tickets,
    get_ticket_status,
    search_tickets_by_query,
)
from backend.rag import ask_knowledge_base
from backend.retry import retry_call
from backend.session_store import session_store
from backend.tools import build_jira_ticket_status_tool
from backend.tracing import traceable

Intent = Literal["knowledge", "create_ticket", "ticket_status", "other"]


class TicketDraft(BaseModel):
    summary: str = Field(description="Concise one-line issue title, max about 120 characters")
    description: str = Field(
        description="Clear factual description of the employee's issue, preserving details from their message"
    )
    category: str = Field(description="One of IT Support, HR, Payroll, Onboarding, General")
    priority: str = Field(description="One of Low, Medium, High; do not exaggerate urgency")


TICKET_PROMPT = ChatPromptTemplate.from_messages(
    [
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
    ]
)

# The prompt template converts the input dictionary into LangChain messages
# before the structured-output model is invoked. Calling llm.with_structured_output
# directly with a dict causes: Invalid input type <class 'dict'>.
ticket_draft_chain = TICKET_PROMPT | llm.with_structured_output(TicketDraft)


class QueryIntentDecision(BaseModel):
    intent: Literal["greeting", "knowledge", "create_ticket", "ticket_status", "other"] = Field(
        description="Classify as greeting, knowledge, create_ticket, ticket_status, or other."
    )


QUERY_INTENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are the first conversational router for SmartDesk. Classify the user's latest message.
- greeting: greetings, thanks, pleasantries, or ordinary social conversation (Hi, hello, how are you, good morning, thanks).
- knowledge: a question seeking HR, IT, payroll, onboarding, or company-policy information, or legitimate troubleshooting guidance.
- create_ticket: the user explicitly asks to report an issue, raise/log/create a support ticket, or requests support intervention.
- ticket_status: asks for an existing Jira ticket, ticket key, status, progress, search, or list of tickets by employee email/issue description.
- other: unrelated or unclear request that does not fit the above.
A problem statement alone is a knowledge/troubleshooting request unless the user explicitly asks to raise a ticket.
Do not classify a greeting as knowledge. Return only the structured intent.""",
        ),
        ("human", "Recent conversation:\n{conversation}\n\nLatest user message: {message}"),
    ]
)
query_intent_chain = QUERY_INTENT_PROMPT | llm.with_structured_output(QueryIntentDecision)

GENERAL_CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are SmartDesk, a friendly employee support assistant. Respond naturally and briefly to greetings, thanks, and casual conversation. Do not search the knowledge base, create Jira tickets, or claim to have performed an action. If appropriate, invite the employee to ask an HR, IT, payroll, onboarding, company-policy, or Jira support question.",
        ),
        ("human", "{message}"),
    ]
)


class TicketExplanation(BaseModel):
    answer: str = Field(
        description="A concise employee-facing explanation based only on the supplied Jira ticket data."
    )


TICKET_EXPLANATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are SmartDesk, an employee support assistant.
Explain Jira ticket information clearly and naturally using ONLY the supplied Jira data.
Do not invent status changes, owners, dates, actions, resolutions, or support-team comments.
If a field is missing, say it is not available. Keep ticket keys and status names exact.
For a ticket list, summarize the number of matching tickets and their key, summary and current status.
For one ticket, summarize its status, priority, assignee, description and latest support-team updates when present.
Return only the requested answer.""",
        ),
        ("human", "Employee request: {question}\\nJira data: {ticket_data}"),
    ]
)
ticket_explanation_chain = TICKET_EXPLANATION_PROMPT | llm.with_structured_output(TicketExplanation)


def _explain_ticket_data(question: str, data: Any) -> str:
    """Generate a grounded natural-language explanation of actual Jira API results."""
    try:
        result = cast(
            TicketExplanation,
            retry_call(
                lambda: ticket_explanation_chain.invoke(
                    {"question": question, "ticket_data": str(data)[:14000]}
                ),
                name="Jira ticket explanation generation",
                attempts=3,
            ),
        )
        return result.answer.strip()
    except Exception:
        logger.exception("LLM Jira ticket explanation failed; returning factual fallback.")
        if isinstance(data, list):
            return (
                f"Jira returned {len(data)} matching ticket(s). The ticket records are shown below."
            )
        key = (
            data.get("key", "the requested ticket")
            if isinstance(data, dict)
            else "the requested ticket"
        )
        status = data.get("status", "not available") if isinstance(data, dict) else "not available"
        return f"Jira ticket {key} has status {status}. See the ticket details below."


# Ticket HITL state remains separate; conversation memory is stored in Redis.
_PENDING: dict[str, dict[str, Any]] = {}
_COMPLETED: dict[str, dict[str, Any]] = {}
_SESSION_TTL_SECONDS = int(os.getenv("SMARTDESK_SESSION_TTL_SECONDS", "86400"))
_SESSION_MAX_MESSAGES = int(os.getenv("SMARTDESK_SESSION_MAX_MESSAGES", "12"))
_TICKET_LOCK = RLock()
_EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)


def _get_session_memory(conversation_id: str) -> dict[str, Any]:
    """Load conversation memory from Redis."""
    memory = session_store.get(conversation_id) or {}
    return {
        "employee_email": memory.get("employee_email"),
        "messages": memory.get("messages", []),
        "last_ticket_key": memory.get("last_ticket_key"),
        "active_issue_context": memory.get("active_issue_context", ""),
        "updated_at": memory.get("updated_at", time.time()),
    }


def _remember_turn(
    conversation_id: str,
    role: str,
    content: str,
    employee_email: str | None = None,
    ticket_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist dialogue and employee identity in Redis with TTL."""
    supplied_email = employee_email or (ticket_fields or {}).get("employee_email")
    email_match = _EMAIL_PATTERN.search(content or "") if role == "user" else None
    remembered_email = supplied_email or (email_match.group(0) if email_match else None)

    def update(memory: dict[str, Any]) -> dict[str, Any]:
        memory.setdefault("messages", [])
        memory.setdefault("employee_email", None)
        memory.setdefault("last_ticket_key", None)
        memory.setdefault("active_issue_context", "")
        if remembered_email:
            memory["employee_email"] = str(remembered_email).strip().lower()
        if content and not (
            memory["messages"]
            and memory["messages"][-1].get("role") == role
            and memory["messages"][-1].get("content") == content
        ):
            memory["messages"].append({"role": role, "content": content, "timestamp": time.time()})
            memory["messages"] = memory["messages"][-_SESSION_MAX_MESSAGES:]
        if (
            role == "user"
            and content
            and not re.fullmatch(
                r"\s*(hi|hello|hey|thanks|thank you|good morning|good afternoon|good evening)[!. ]*\s*",
                content,
                re.IGNORECASE,
            )
        ):
            memory["active_issue_context"] = "\n".join(
                item["content"] for item in memory["messages"] if item.get("role") == "user"
            )[-6000:]
        return memory

    memory = session_store.update(conversation_id, update)
    return {
        "employee_email": memory.get("employee_email"),
        "messages": memory.get("messages", []),
        "last_ticket_key": memory.get("last_ticket_key"),
        "active_issue_context": memory.get("active_issue_context", ""),
    }


def _remember_assistant_response(conversation_id: str, response: dict[str, Any]) -> None:
    """Persist a concise assistant turn so later messages can resolve references."""
    if not isinstance(response, dict):
        return
    content = response.get("answer") or response.get("message")
    if response.get("type") == "ticket_created":
        ticket = response.get("ticket") or {}
        content = f"Created Jira ticket {ticket.get('key', '')}: {ticket.get('summary', '')}"
    if content:
        _remember_turn(conversation_id, "assistant", str(content)[:3000])


def _conversation_transcript(history: list[dict[str, Any]], max_chars: int = 9000) -> str:
    lines = []
    for item in history:
        role = "Employee" if item.get("role") == "user" else "SmartDesk"
        content = str(item.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)[-max_chars:]


def _conversation_user_context(history: list[dict[str, Any]], latest_message: str) -> str:
    turns = [
        str(x.get("content", "")).strip()
        for x in history
        if x.get("role") == "user" and x.get("content")
    ]
    if latest_message and (not turns or turns[-1] != latest_message):
        turns.append(latest_message)
    return "\n".join(f"- {x}" for x in turns[-12:])[-6000:]


def _remember_ticket_key(conversation_id: str, ticket_key: str | None) -> None:
    if not ticket_key:
        return

    def update(memory: dict[str, Any]) -> dict[str, Any]:
        memory["last_ticket_key"] = ticket_key
        return memory

    session_store.update(conversation_id, update)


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
    conversation_history: list[dict[str, Any]]
    last_ticket_key: str | None
    active_issue_context: str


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
            "employee_id": pending.get("employee_id", ""),
            "labels": pending.get("labels", []),
            "original_query": pending.get("original_query", ""),
        },
        "message": "Please preview the ticket details. No Jira ticket has been created. Select Confirm to create it or Cancel to discard the request.",
    }


def _prepare_ticket(
    conversation_id: str, message: str, employee_email: str | None, issue_context: str = ""
) -> dict:
    drafting_context = issue_context.strip() or message
    draft = cast(
        TicketDraft,
        retry_call(
            lambda: ticket_draft_chain.invoke(
                {
                    "message": f"Current employee request: {message}\n\nRelevant employee-provided conversation context:\n{drafting_context}"
                }
            ),
            name="Ticket draft generation",
            attempts=3,
        ),
    )
    pending: dict[str, Any] = {
        "summary": draft.summary.strip()[:250],
        "description": draft.description.strip(),
        "category": draft.category.strip() or "General",
        "priority": draft.priority.strip() or "Medium",
        "original_query": message,
        "employee_email": employee_email,
        "employee_id": "",
        "labels": [],
    }
    if not pending["summary"] or not pending["description"]:
        raise ValueError("The ticket draft did not contain a summary and description")
    with _TICKET_LOCK:
        _COMPLETED.pop(conversation_id, None)
        _PENDING[conversation_id] = pending
    return _preview_payload(conversation_id, pending)


class DuplicateTicketDecision(BaseModel):
    is_duplicate: bool = Field(
        description="True only when an existing ticket reports the same underlying issue, not merely the same broad category."
    )
    matching_ticket_key: str | None = Field(
        default=None, description="Existing Jira issue key that best matches, or null."
    )
    reason: str = Field(description="Brief explanation of the overlap or why the issues differ.")


DUPLICATE_CHECK_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are checking whether a proposed employee support ticket duplicates an existing Jira ticket.
Compare the underlying problem, affected service/device, symptoms and context. Treat paraphrases and reordered wording as potential duplicates.
Do NOT call tickets duplicates just because they share generic words (for example 'VPN', 'laptop', 'access') if the actual problem differs.
Only select a matching ticket when the evidence strongly indicates the same unresolved issue. Prefer an existing Open, To Do, In Progress, Reopened or Waiting status over a resolved/closed issue.
If none is a strong match, set is_duplicate=false and matching_ticket_key=null. Never invent ticket keys.""",
        ),
        (
            "human",
            """Proposed ticket:
Summary: {summary}
Description: {description}

Existing Jira tickets (JSON):
{candidates}""",
        ),
    ]
)
duplicate_check_chain = DUPLICATE_CHECK_PROMPT | llm.with_structured_output(DuplicateTicketDecision)


def _find_duplicate_ticket(session: dict, pending: dict) -> dict | None:
    """Use Jira's employee-email search plus exact/LLM similarity checks before creation."""
    candidates = get_employee_tickets(session, pending["employee_email"], max_results=50)
    if not candidates:
        return None

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (value or "").casefold()).strip()

    proposed_summary = normalize(pending.get("summary", ""))
    # Deterministic exact-summary match first; no LLM needed for an obvious duplicate.
    for candidate in candidates:
        if proposed_summary and proposed_summary == normalize(candidate.get("summary", "")):
            return {
                **candidate,
                "duplicate_reason": "The existing Jira ticket has the same normalized summary.",
            }

    # Keep the prompt compact and provide only factual fields returned by Jira.
    compact = [
        {
            "key": item.get("key"),
            "summary": item.get("summary"),
            "description": (item.get("description") or "")[:1200],
            "status": item.get("status"),
            "updated": item.get("updated"),
        }
        for item in candidates
    ]
    decision = cast(
        DuplicateTicketDecision,
        retry_call(
            lambda: duplicate_check_chain.invoke(
                {
                    "summary": pending.get("summary", ""),
                    "description": pending.get("description", ""),
                    "candidates": str(compact),
                }
            ),
            name="Duplicate ticket analysis",
            attempts=2,
        ),
    )
    if not decision.is_duplicate or not decision.matching_ticket_key:
        return None
    match = next(
        (
            item
            for item in candidates
            if item.get("key", "").casefold() == decision.matching_ticket_key.casefold()
        ),
        None,
    )
    if not match:
        # Fail closed: never display an LLM-invented or unverified issue key.
        logger.warning(
            "LLM duplicate check returned an unknown Jira key: %s", decision.matching_ticket_key
        )
        return None
    return {**match, "duplicate_reason": decision.reason}


def _confirmation_node(state: SmartDeskState) -> dict:
    conversation_id = state["conversation_id"]
    with _TICKET_LOCK:
        if conversation_id in _COMPLETED:
            return {"response": _COMPLETED[conversation_id]}
        pending = _PENDING.get(conversation_id)
        if not pending:
            return {
                "response": {
                    "type": "no_pending_ticket",
                    "message": "There is no pending ticket to confirm. Please submit your question again.",
                }
            }
        decision = state.get("confirm_ticket")
        if pending.get("creating"):
            return {
                "response": {
                    "type": "ticket_creation_in_progress",
                    "message": "Your Jira ticket is currently being submitted. Please wait for the result.",
                }
            }
        email = state.get("employee_email")
        if email:
            pending["employee_email"] = email.strip().lower()
        description_override = (state.get("ticket_description_override") or "").strip()
        supplied_fields = state.get("ticket_fields") or {}
        for field in (
            "summary",
            "description",
            "employee_id",
            "employee_email",
            "priority",
            "labels",
        ):
            if field in supplied_fields and supplied_fields[field] is not None:
                pending[field] = supplied_fields[field]
        if description_override:
            pending["description"] = description_override
        if decision is False:
            _PENDING.pop(conversation_id, None)
            response = {
                "type": "ticket_cancelled",
                "requires_confirmation": False,
                "message": "The ticket request has been cancelled. No Jira ticket was created.",
            }
            _COMPLETED[conversation_id] = response
            return {"response": response}
        if decision is not True:
            return {"response": _preview_payload(conversation_id, pending)}
        # Validate every required field on the server as well as in the UI.
        # Never call Jira unless all required values are present and valid.
        required_fields = {
            "summary": "Issue summary is required.",
            "description": "Issue description is required.",
            "employee_id": "Employee ID is required.",
            "employee_email": "Employee email is required.",
        }
        field_errors = {
            field: message
            for field, message in required_fields.items()
            if not str(pending.get(field) or "").strip()
        }
        import re

        email_value = str(pending.get("employee_email") or "").strip()
        if email_value and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email_value):
            field_errors["employee_email"] = "Enter a valid employee email address."
        if field_errors:
            preview = _preview_payload(conversation_id, pending)
            preview["field_errors"] = field_errors
            preview["message"] = (
                "Please complete or correct the highlighted required fields before creating the Jira ticket."
            )
            return {"response": preview}
        if not state.get("jira_session"):
            # The Jira session may have expired between preview and confirmation.
            # Discard the draft and require a fresh request after Jira is connected.
            with _TICKET_LOCK:
                _PENDING.pop(conversation_id, None)
                _COMPLETED.pop(conversation_id, None)
            return {
                "response": {
                    "type": "jira_not_connected",
                    "requires_confirmation": False,
                    "message": "Connect your Jira account and then submit a new Jira ticket request for your support request.",
                }
            }
        # Reserve the pending record while the network request is in progress to avoid double submissions.
        pending["creating"] = True
    try:
        # Duplicate guard runs after explicit user confirmation and immediately
        # before Jira create. A match blocks creation and returns the real issue key.
        jira_session = state.get("jira_session")
        if not jira_session:
            raise ValueError("Jira session is required for ticket creation.")
        duplicate = _find_duplicate_ticket(jira_session, pending)
        if duplicate:
            existing_key = duplicate.get("key")
            site_url = (state.get("jira_session") or {}).get("site_url", "").rstrip("/")
            duplicate_payload: dict[str, Any] = {
                "type": "duplicate_ticket_found",
                "requires_confirmation": False,
                "duplicate_ticket": duplicate,
                "message": (
                    f"A similar support ticket already exists: {existing_key} "
                    f"({duplicate.get('status', 'Unknown')}). I did not create another ticket. "
                    "Please review the existing Jira issue before raising a new one."
                ),
            }
            if site_url and existing_key:
                duplicate_payload["duplicate_ticket"]["url"] = f"{site_url}/browse/{existing_key}"
            with _TICKET_LOCK:
                _PENDING.pop(conversation_id, None)
                _COMPLETED[conversation_id] = duplicate_payload
            return {"response": duplicate_payload}

        ticket: dict[str, Any] = create_ticket(
            jira_session,
            summary=pending["summary"],
            description=pending["description"],
            employee_id=pending["employee_id"],
            employee_email=pending["employee_email"],
            priority=pending.get("priority", "Medium"),
            labels=pending.get("labels", []),
        )
        # Read the real Jira workflow status after creation. This is best-effort:
        # a status-read failure must not turn a successfully created issue into
        # a reported creation failure (which could encourage a duplicate retry).
        if ticket.get("key"):
            try:
                latest = get_ticket_status(jira_session, ticket["key"])
                for attr in (
                    "status",
                    "status_category",
                    "summary",
                    "priority",
                    "assignee",
                    "created",
                    "updated",
                ):
                    if latest.get(attr) is not None:
                        ticket[attr] = latest[attr]
            except Exception as status_exc:
                logger.warning(
                    "Ticket %s was created, but its initial status could not be retrieved: %s",
                    ticket["key"],
                    status_exc,
                )
                ticket["status"] = "Created — status refresh unavailable"
                ticket["status_category"] = None
        _remember_ticket_key(conversation_id, ticket.get("key"))
        response = {
            "type": "ticket_created",
            "requires_confirmation": False,
            "ticket": ticket,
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
        error_text = str(exc)
        ambiguous = (
            "may already have been created" in error_text.lower()
            or "did not return a definitive response" in error_text.lower()
        )
        return {
            "response": {
                "type": "ticket_creation_error",
                "requires_confirmation": False,
                "message": (
                    "Jira did not return a definitive result. The ticket may already exist. Check Jira for a matching issue before trying again."
                    if ambiguous
                    else "Jira could not create the ticket. Check the Jira connection, project permissions and required fields, then correct the issue and try again."
                ),
                "retryable": not ambiguous,
                "error": error_text[:500],
            }
        }


class ContextualQuery(BaseModel):
    standalone_query: str = Field(
        description="A standalone knowledge-base search query based on the latest message and relevant conversation context."
    )


CONTEXTUAL_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Rewrite the latest employee message as a standalone knowledge-base search query using the conversation transcript. Resolve references such as 'it', 'that', 'still not working', and 'what about this'. Preserve the subject and facts. Do not answer, invent facts, or combine unrelated topics. If already standalone, keep it essentially unchanged.""",
        ),
        ("human", "Conversation:\n{transcript}\n\nLatest employee message: {message}"),
    ]
)
contextual_query_chain = CONTEXTUAL_QUERY_PROMPT | llm.with_structured_output(ContextualQuery)


def knowledge_node(state: SmartDeskState) -> dict:
    """Answer from RAG, resolving follow-up references from the full recent dialogue."""
    message = state["message"]
    history = state.get("conversation_history", [])
    retrieval_query = message
    if len(history) > 1:
        try:
            rewritten = cast(
                ContextualQuery,
                retry_call(
                    lambda: contextual_query_chain.invoke(
                        {"transcript": _conversation_transcript(history), "message": message}
                    ),
                    name="Contextual query rewriting",
                    attempts=2,
                ),
            )
            if rewritten.standalone_query.strip():
                retrieval_query = rewritten.standalone_query.strip()
        except Exception:
            logger.exception("Contextual query rewriting failed; using latest message")

    try:
        result = ask_knowledge_base(retrieval_query)
    except Exception as exc:
        logger.exception("Knowledge-base request failed")
        return {
            "response": {
                "type": "service_error",
                "answer": "I couldn't complete the knowledge-base search because a service is temporarily unavailable. Please try again shortly.",
                "message": "No Jira ticket has been created. Your request was not escalated because the knowledge service failed.",
                "retryable": True,
                "error": str(exc)[:300],
            }
        }
    if result.get("escalate"):
        response = {
            "type": "knowledge_insufficient",
            "answer": "I don't have enough information in the knowledge base.",
            "message": (
                "Would you like me to create a new Jira support ticket for this "
                "HR, IT, Policies, or Onboarding query?"
            ),
            "ticket_request_context": state.get("active_issue_context") or message,
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
            "retrieval_status": result.get("retrieval_status"),
            "retrieval_strategy": result.get("retrieval_strategy"),
        }
    else:
        response = {
            "type": "knowledge_answer",
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "retrieved_count": result.get("retrieved_count", 0),
            "retrieval_status": result.get("retrieval_status"),
            "retrieval_strategy": result.get("retrieval_strategy"),
            "generation_status": result.get("generation_status"),
            "answer_generated_by": result.get("answer_generated_by"),
            "answer_generation_method": result.get("answer_generation_method"),
        }
    return {"rag_result": result, "response": response}


def explicit_ticket_node(state: SmartDeskState) -> dict:
    """Only prepare a ticket preview when Jira is already connected."""
    conversation_id = state["conversation_id"]
    if not state.get("jira_session"):
        # Do not leave a pending draft behind while the employee connects Jira.
        with _TICKET_LOCK:
            _PENDING.pop(conversation_id, None)
            _COMPLETED.pop(conversation_id, None)
        return {
            "response": {
                "type": "jira_not_connected",
                "requires_confirmation": False,
                "message": "Connect your Jira account and then submit a new Jira ticket request for your support request.",
            }
        }

    # Explicit user request + active Jira session: show preview, then require confirmation.
    issue_context = _conversation_user_context(
        state.get("conversation_history", []), state["message"]
    )
    return {
        "response": _prepare_ticket(
            conversation_id, state["message"], state.get("employee_email"), issue_context
        )
    }


def _ticket_search_query(message: str) -> str:
    """Remove common ticket-search phrasing and retain the issue description."""
    query = (message or "").strip()
    patterns = [
        r"^\s*(?:is there|are there|if there is)\s+(?:any\s+)?(?:a\s+)?(?:jira\s+)?tickets?\s+(?:created|raised|logged)\s+(?:for|about|on)\s+",
        r"^\s*(?:is there|are there|if there is)\s+(?:a\s+)?jira\s+(?:ticket\s+)?(?:created|raised|logged)\s+(?:for|about|on)\s+",
        r"^\s*(?:has|have)\s+(?:a\s+)?jira\s+(?:ticket\s+)?been\s+(?:created|raised|logged)\s+(?:for|about|on)\s+",
        r"^\s*(?:has|have)\s+(?:a\s+)?(?:jira\s+)?ticket\s+been\s+(?:created|raised|logged)\s+(?:for|about|on)\s+",
        r"^\s*(?:check|find|search)\s+(?:if\s+)?(?:a\s+)?(?:jira\s+)?ticket\s+(?:exists\s+)?(?:for|about|on)?\s*",
        r"^\s*(?:search jira for|find jira tickets? for|show (?:all )?tickets? related to|(?:show|list) (?:all )?tickets? for|tickets? for)\s+",
        r"^\s*(?:is there|are there)\s+(?:an?\s+)?existing\s+(?:jira\s+)?ticket\s+(?:for|about|on)\s+",
    ]
    for pattern in patterns:
        updated = re.sub(pattern, "", query, flags=re.IGNORECASE)
        if updated != query:
            query = updated
            break
    query = re.sub(r"[?!.]+$", "", query).strip().strip("\"' ")
    return query


def ticket_status_node(state: SmartDeskState) -> dict:
    """Look up a Jira key, list an employee's tickets, or search by issue text."""
    session = state.get("jira_session")
    if not session:
        return {
            "response": {
                "type": "jira_not_connected",
                "message": (
                    "Jira is not connected. Please click Connect Jira to authorize your Jira account. "
                    "After connecting, submit your ticket search again to retrieve ticket details."
                ),
            }
        }

    message = state.get("message", "")
    key_match = re.search(r"\b([A-Z][A-Z0-9]+-\d+)\b", message.upper())

    # A follow-up may refer to the ticket created earlier in this conversation.
    if not key_match and re.search(
        r"\b(status|details|updates|refresh|progress)\b|what is its|how is it",
        message,
        re.IGNORECASE,
    ):
        previous_result = _COMPLETED.get(state.get("conversation_id", ""), {})
        previous_ticket = (
            previous_result.get("ticket", {})
            if previous_result.get("type") == "ticket_created"
            else {}
        )
        previous_key = previous_ticket.get("key") or state.get("last_ticket_key")
        if previous_key:
            key_match = re.match(r"(.*)", previous_key)

    try:
        if key_match:
            issue_key = key_match.group(1)
            status_tool = build_jira_ticket_status_tool(session)
            ticket = status_tool.invoke({"issue_key": issue_key})
            answer = _explain_ticket_data(
                f"Explain the latest Jira ticket details for {ticket['key']}.",
                ticket,
            )
            return {
                "response": {
                    "type": "ticket_details",
                    "answer": answer,
                    "ticket": ticket,
                    "message": f"Here are the latest details and support-team updates for {ticket['key']}.",
                }
            }

        email = state.get("employee_email")
        if not email:
            email_match = re.search(
                r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", message, re.IGNORECASE
            )
            email = email_match.group(0).strip().lower() if email_match else None

        if email:
            # Return the full historical result set (up to the Jira search safety cap).
            tickets = get_employee_tickets(session, email, max_results=1000)
            answer = _explain_ticket_data(
                f"Summarize the Jira tickets associated with employee {email}.",
                tickets,
            )
            return {
                "response": {
                    "type": "ticket_status",
                    "answer": answer,
                    "lookup": "employee_email",
                    "employee_email": email,
                    "tickets": tickets,
                    "message": (
                        f"Found {len(tickets)} Jira ticket(s) associated with {email}. "
                        "Tickets are ordered by creation date, newest first."
                        if tickets
                        else f"No Jira tickets were found for {email}."
                    ),
                }
            }

        query = _ticket_search_query(message)
        if not query or len(query) < 3:
            return {
                "response": {
                    "type": "request_email",
                    "message": (
                        "Please provide an employee email address to list that employee's tickets, "
                        "a Jira key such as SD-123, or a few words describing the issue to search Jira."
                    ),
                }
            }

        tickets = search_tickets_by_query(session, query, max_results=100)
        answer = _explain_ticket_data(
            f"Summarize Jira tickets matching this issue description: {query}",
            tickets,
        )
        return {
            "response": {
                "type": "ticket_status",
                "answer": answer,
                "lookup": "query",
                "search_query": query,
                "tickets": tickets,
                "message": (
                    f"Found {len(tickets)} Jira ticket(s) matching '{query}'."
                    if tickets
                    else "There are no Jira tickets matching with issue description"
                ),
            }
        }
    except Exception as exc:
        logger.exception("Jira ticket-status lookup failed")
        return {"response": {"type": "ticket_status_error", "message": str(exc)}}


def clarification_node(state: SmartDeskState) -> dict:
    return {
        "response": {
            "type": "clarification",
            "message": "Sorry i don't know. Please ask anything related to HR, IT, payroll, onboarding or company-policy question, or describe a support issue.",
        }
    }


def route_by_intent(state: SmartDeskState) -> str:
    # Continue a pending ticket flow when the employee supplies an email, even
    # though confirm_ticket remains None. Never rerun RAG for that follow-up.
    if state.get("confirm_ticket") is not None or state.get("conversation_id") in _PENDING:
        return "confirmation"

    message = (state.get("message") or "").casefold()
    ticket_lookup_phrases = (
        "jira ticket",
        "jira issue",
        "existing ticket",
        "existing jira",
        "ticket status",
        "show my tickets",
        "list my tickets",
        "show tickets",
        "list tickets",
        "find tickets",
        "search jira",
        "ticket created",
        "tickets created",
        "ticket raised",
        "tickets raised",
        "is there a jira",
        "jira created for",
        "was this issue logged",
        "was a ticket created",
        "tickets for",
        "ticket for employee",
        "employee tickets",
        "does a ticket exist",
        "is there a ticket",
        "check if ticket",
        "list all tickets",
        "show all tickets",
    )
    jira_lookup_language = "jira" in message and any(
        word in message
        for word in (
            "created",
            "exists",
            "ticket",
            "issue",
            "search",
            "find",
            "show",
            "list",
            "raised",
        )
    )
    email_only = bool(re.fullmatch(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", message.strip()))
    email_ticket_request = bool(
        re.search(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", message)
    ) and any(word in message for word in ("ticket", "jira", "list", "show", "raised", "created"))
    if state.get("intent") == "knowledge" and (
        any(phrase in message for phrase in ticket_lookup_phrases)
        or jira_lookup_language
        or email_only
        or email_ticket_request
    ):
        return "ticket_status"

    return {
        "knowledge": "knowledge",
        "create_ticket": "explicit_ticket",
        "ticket_status": "ticket_status",
    }.get(state.get("intent", "knowledge"), "other")


def build_smartdesk_graph():
    graph = StateGraph(SmartDeskState)
    graph.add_node("knowledge", knowledge_node)
    graph.add_node("explicit_ticket", explicit_ticket_node)
    graph.add_node("confirmation", _confirmation_node)
    graph.add_node("ticket_status", ticket_status_node)
    graph.add_node("other", clarification_node)
    graph.add_conditional_edges(
        START,
        route_by_intent,
        {
            "knowledge": "knowledge",
            "explicit_ticket": "explicit_ticket",
            "confirmation": "confirmation",
            "ticket_status": "ticket_status",
            "other": "other",
        },
    )
    for node in ("knowledge", "explicit_ticket", "confirmation", "ticket_status", "other"):
        graph.add_edge(node, END)
    return graph.compile()


smartdesk_graph = build_smartdesk_graph()


@traceable(
    name="SmartDesk Request", run_type="chain", tags=["smartdesk", "langgraph", "employee-support"]
)
def run_smartdesk_graph(
    *,
    conversation_id: str,
    message: str,
    intent: Intent = "knowledge",
    employee_email: str | None = None,
    confirm_ticket: bool | None = None,
    ticket_description_override: str | None = None,
    ticket_fields: dict | None = None,
    jira_session: dict | None = None,
) -> dict:
    message = (message or "").strip()
    if not conversation_id or not message:
        raise ValueError("conversation_id and message are required")

    # Remember employee identity and recent turns across requests sharing this conversation_id.
    session_memory = _remember_turn(conversation_id, "user", message, employee_email, ticket_fields)
    employee_email = session_memory.get("employee_email")

    # A confirmation/cancellation or a follow-up to a pending preview must
    # continue its existing HITL workflow without reclassifying the message.
    has_pending_ticket = conversation_id in _PENDING
    effective_intent = intent
    if confirm_ticket is None and not has_pending_ticket:
        # Input guards run before any routing LLM, RAG call, ticket draft, or Jira tool.
        blocked = check_input(message)
        if blocked:
            return blocked

        # LLM-first conversational classification. Greetings are answered by
        # the LLM directly and never enter RAG or Jira workflows.
        try:
            decision = cast(
                QueryIntentDecision,
                retry_call(
                    lambda: query_intent_chain.invoke(
                        {
                            "message": message,
                            "conversation": _conversation_transcript(
                                session_memory.get("messages", [])
                            ),
                        }
                    ),
                    name="Intent classification",
                    attempts=2,
                ),
            )
            inferred_intent = decision.intent
        except Exception:
            logger.exception("SmartDesk intent classification failed; using selected UI intent")
            inferred_intent = intent

        if inferred_intent == "greeting":
            try:
                greeting = GENERAL_CHAT_PROMPT | llm
                answer = retry_call(
                    lambda: greeting.invoke({"message": message}).content,
                    name="Greeting response generation",
                    attempts=2,
                )
            except Exception:
                logger.exception("SmartDesk general-chat response failed")
                answer = "Hello! I'm SmartDesk. How can I help with an HR, IT, payroll, onboarding, policy, or Jira support question today?"
            response = {"type": "general_chat", "answer": str(answer).strip()}
            _remember_assistant_response(conversation_id, response)
            return response

        # Natural-language intent is authoritative. Merely selecting a UI mode
        # must not create a ticket unless the message explicitly asks to raise/log it.
        # Ticket lookup remains available from the dedicated UI lookup controls.
        if intent == "ticket_status":
            effective_intent = "ticket_status"
        else:
            effective_intent = (
                inferred_intent
                if inferred_intent in ("knowledge", "create_ticket", "ticket_status", "other")
                else "knowledge"
            )

    state: SmartDeskState = {
        "conversation_id": conversation_id,
        "message": message,
        "intent": effective_intent,
        "employee_email": employee_email,
        "confirm_ticket": confirm_ticket,
        "ticket_description_override": ticket_description_override,
        "ticket_fields": ticket_fields,
        "jira_session": jira_session,
        "conversation_history": session_memory.get("messages", []),
        "last_ticket_key": session_memory.get("last_ticket_key"),
        "active_issue_context": session_memory.get("active_issue_context", ""),
    }
    # This config is inherited by the graph and its child LangChain runs.
    # Do not add employee email, message text, Jira session data or ticket data
    # to metadata/tags. The root and child payloads are hidden by default.
    graph_config = {
        "run_name": "SmartDesk LangGraph Workflow",
        "tags": ["smartdesk", "langgraph", f"intent:{effective_intent}"],
        "metadata": {
            "application": "SmartDeskAI",
            "environment": os.getenv("APP_ENV", "development"),
            "langsmith_project": LANGSMITH_PROJECT,
            "jira_connected": bool(jira_session),
        },
    }
    result = smartdesk_graph.invoke(state, config=graph_config)
    response = result.get("response", {"type": "error", "message": "No response was produced."})
    _remember_assistant_response(conversation_id, response)
    return response
