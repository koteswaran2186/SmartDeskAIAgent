"""LangGraph orchestration: grounded RAG first, Jira only after confirmation."""

from __future__ import annotations

import json
import operator
from contextlib import nullcontext
import os
import re
import time
from typing import Annotated, Any, Literal, TypedDict, cast

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send

from backend.config import LANGSMITH_PROJECT, llm, logger
from backend.context.manager import append_turn_to_record, context_manager
from backend.guardrails import check_input
from backend.long_term_memory import (
    format_memory_context, remember_employee_message, retrieve_employee_memories,
    remember_employee_turn, retrieve_employee_conversation_history,
    remember_employee_query_answer, retrieve_cached_employee_answer,
)
from backend.jira_service import (
    create_ticket,
    get_employee_tickets,
    get_ticket_status,
    search_tickets_by_query,
)
from backend.prompts import (
    DUPLICATE_CHECK_PROMPT,
    MULTI_AGENT_ROUTER_PROMPT,
    MULTI_AGENT_SYNTHESIS_PROMPT,
    MULTI_AGENT_COLLABORATION_PROMPT,
    CollaborationDecision,
    QUERY_INTENT_PROMPT,
    SPECIALIST_AGENT_PROMPTS,
    TICKET_EXPLANATION_PROMPT,
    TICKET_PROMPT,
    DuplicateTicketDecision,
    MultiAgentRoutingDecision,
    QueryIntentDecision,
    TicketDraft,
    TicketExplanation,
)
from backend.rag import retrieval_budget
from backend.retry import retry_call
from backend.session_store import (
    _clear_pending_ticket,
    _get_completed_ticket,
    _get_pending_ticket,
    _set_completed_ticket,
    _set_pending_ticket,
    session_store,
)
from backend.tools import (
    build_jira_agent_tools,
    build_jira_ticket_status_tool,
    build_knowledge_agent_tool,
)
from backend.tracing import traceable, tracing_context
from backend.config import get_logger

Intent = Literal["knowledge", "create_ticket", "ticket_status", "other", "greeting"]

logger = get_logger("graph")
# The prompt template converts the input dictionary into LangChain messages
# before the structured-output model is invoked. Calling llm.with_structured_output
# directly with a dict causes: Invalid input type <class 'dict'>.
ticket_draft_chain = TICKET_PROMPT | llm.with_structured_output(TicketDraft,method="function_calling")
query_intent_chain = QUERY_INTENT_PROMPT | llm.with_structured_output(QueryIntentDecision,method="function_calling")
ticket_explanation_chain = TICKET_EXPLANATION_PROMPT | llm.with_structured_output(TicketExplanation,method="function_calling")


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
        logger.info("Inside of explain_ticket_data")
        return result.answer.strip()
    except Exception:
        logger.exception("LLM Jira ticket explanation failed; returning factual fallback.")
        if isinstance(data, list):
            return (
                f"I found {len(data)} matching Jira ticket(s)."
            )
        key = (
            data.get("key", "the requested ticket")
            if isinstance(data, dict)
            else "the requested ticket"
        )
        status = data.get("status", "not available") if isinstance(data, dict) else "not available"
        return f"Jira ticket {key} has status {status}."


# Ticket HITL state remains separate; conversation memory is stored in Redis.
_SESSION_MAX_MESSAGES = int(os.getenv("SMARTDESK_SESSION_MAX_MESSAGES", "12"))


def _is_affirmative_escalation_reply(message: str) -> bool:
    """Recognize concise natural-language approvals for a pending escalation."""
    return bool(re.fullmatch(
        r"\s*(?:yes(?:\s*,?\s*please)?|y|sure|please do|go ahead|create it|raise it|submit it)[!.\s]*",
        message or "",
        re.IGNORECASE,
    ))


_INSUFFICIENT_RETRIEVAL_STATUSES = {
    "no_retrieved_documents",
    "below_confidence_threshold",
    "insufficient_evidence",
}


def _is_negative_ticket_reply(message: str) -> bool:
    """Recognize an explicit rejection/cancellation of a pending ticket preview."""
    return bool(re.fullmatch(
        r"\s*(?:no|n|nope)(?:\s*[,;.-]\s*|\s+)(?:cancel(?:\s+it)?|reject(?:\s+it)?|don't\s+create|do\s+not\s+create|not\s+now)[!.\s]*|"
        r"\s*(?:no|n|nope|cancel(?:\s+it)?|reject(?:\s+it)?|don't\s+create|do\s+not\s+create|not\s+now)[!.\s]*",
        message or "",
        re.IGNORECASE,
    ))



def _clear_ticket_workflow(conversation_id: str) -> None:
    """Clear transient escalation/ticket-action state without deleting chat or auth data."""
    _clear_pending_ticket(conversation_id)
_EMAIL_PATTERN = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
_HISTORY_LOOKUP_PATTERN = re.compile(
    r"\b(?:what\s+(?:(?:did|have)\s+i\s+ask(?:ed)?|are\s+the)\b.{0,70}"
    r"(?:question|questions|list|history)|"
    r"(?:what|which)\s+questions?\s+(?:did\s+i\s+)?ask(?:ed)?|"
    r"what\s+(?:did|have)\s+i\s+ask(?:ed)?\s+(?:about|regarding|on)\b|"
    r"(?:previous|earlier|past|recent)\s+(?:chat|conversation|session|questions?|messages?)|"
    r"last\s+conversation|show\s+(?:me\s+)?(?:my\s+)?(?:recent\s+)?questions?|"
    r"list\s+(?:all\s+)?(?:my\s+)?questions?|"
    r"my\s+question\s+history|what\s+did\s+i\s+ask\s+(?:earlier|before|just\s+now))\b",
    re.IGNORECASE,
)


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
    logger.info("Inside of _remember_turn")
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        """ Write or update a serialized session/checkpoint value in Redis. """
        memory.setdefault("messages", [])
        memory.setdefault("employee_email", None)
        memory.setdefault("last_ticket_key", None)
        memory.setdefault("active_issue_context", "")
        logger.info("Inside of update memory")
        if remembered_email:
            memory["employee_email"] = str(remembered_email).strip().lower()
        if content and not (
            memory["messages"]
            and memory["messages"][-1].get("role") == role
            and memory["messages"][-1].get("content") == content
        ):
            memory["messages"].append({"role": role, "content": content, "timestamp": time.time()})
            memory["messages"] = memory["messages"][-_SESSION_MAX_MESSAGES:]
        # Keep a separate rolling context summary in the same Redis transaction.
        # This preserves the existing short history contract while retaining older context.
        append_turn_to_record(memory, role, content)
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


def _retrieve_short_term_cached_answer(history: list[dict[str, Any]], query: str) -> str | None:
    """Find an exact prior Q&A pair in the active Redis conversation."""
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()
    target = normalize(query)
    if not target:
        return None
    items = list(history or [])
    for index in range(len(items) - 2, -1, -1):
        current = items[index]
        following = items[index + 1] if index + 1 < len(items) else {}
        if current.get("role") == "user" and normalize(current.get("content")) == target:
            if following.get("role") == "assistant":
                answer = str(following.get("content") or "").strip()
                if answer:
                    return answer
    return None


def _sanitize_generated_answer(value: str) -> str:
    """Remove internal dataset/file narration and ticket-link wording from answers."""
    answer = str(value or "")
    patterns = [
        r"(?i)(?:here\s+(?:is|are)\s+)?(?:the\s+)?ticket\s+records?\s+(?:from|in)\s+[^.!?]*(?:\.json|json\s+file)[^.!?]*[.!?]?",
        r"(?i)\b(?:view|open)\s+(?:the\s+)?ticket(?:\s+and\s+(?:link|url))?[^.!?]*[.!?]?",
        r"(?i)\b(?:ticket|jira)\s+(?:view|open)\s+link\s*:?\s*https?://\S+",
    ]
    for pattern in patterns:
        answer = re.sub(pattern, "", answer)
    answer = re.sub(r"https?://\S+", "", answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer.strip()


def _remember_assistant_response(
    conversation_id: str, response: dict[str, Any], employee_id: str | None = None,
    user_question: str | None = None,
) -> None:
    """Persist a concise assistant turn in both current-chat and employee history."""
    if not isinstance(response, dict):
        return
    logger.info("Inside of _remember_assistant_response")
    content = response.get("answer") or response.get("message")
    if response.get("type") == "ticket_created":
        ticket = response.get("ticket") or {}
        content = f"Created Jira ticket {ticket.get('key', '')}: {ticket.get('summary', '')}"
    if content:
        content = str(content)[:3000]
        _remember_turn(conversation_id, "assistant", content)
        if employee_id:
            try:
                remember_employee_turn(employee_id, "assistant", content, conversation_id)
            except Exception:
                logger.exception("Could not persist employee assistant history")
            # Cache only reusable text answers. Never cache Jira actions/results or
            # HITL payloads as reusable answers.
            reusable_types = {"multi_agent_response", "knowledge", "answer", "conversation_history"}
            if user_question and response.get("type") in reusable_types and content:
                try:
                    remember_employee_query_answer(employee_id, user_question, content)
                except Exception:
                    logger.exception("Could not persist employee Q&A cache")


def _conversation_transcript(history: list[dict[str, Any]], max_chars: int = 9000) -> str:
    """ Internal helper that supports the conversation transcript operation. """
    lines = []
    logger.info("Inside of _conversation_transcript")
    for item in history:
        role = {"user": "Employee", "assistant": "SmartDesk", "memory": "Long-term memory"}.get(item.get("role"), "Context")
        content = str(item.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)[-max_chars:]


def _conversation_user_context(history: list[dict[str, Any]], latest_message: str) -> str:
    """ Internal helper that supports the conversation user context operation. """
    turns = [
        str(x.get("content", "")).strip()
        for x in history
        if x.get("role") == "user" and x.get("content")
    ]
    logger.info("Inside of _conversation_user_context")
    if latest_message and (not turns or turns[-1] != latest_message):
        turns.append(latest_message)
    return "\n".join(f"- {x}" for x in turns[-12:])[-6000:]


def _remember_ticket_key(conversation_id: str, ticket_key: str | None) -> None:
    """ Internal helper that supports the remember ticket key operation. """
    if not ticket_key:
        return
    logger.info("Inside of _remember_ticket_key")
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        """ Write or update a serialized session/checkpoint value in Redis. """
        memory["last_ticket_key"] = ticket_key
        return memory

    session_store.update(conversation_id, update)


class SmartDeskState(TypedDict, total=False):
    """ Implement the SmartDeskState operation used by this module. """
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
    context_summary: str
    context_recent_turns: list[dict[str, Any]]
    active_task: str
    current_intent: str
    task_status: str
    collected_information: dict[str, Any]
    task_description: str
    selected_agents: list[str]
    agent_results: Annotated[list[dict[str, Any]], operator.add]
    agent_errors: Annotated[list[str], operator.add]
    collaboration_round: int


def _preview_payload(conversation_id: str, pending: dict) -> dict:
    """ Create the employee-facing ticket preview structure used by the confirmation UI. """
    logger.info("Inside of _preview_payload")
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
        "message": "Here is the ticket I will create for you. Shall i go ahead?",
    }


def _prepare_ticket(
    conversation_id: str,
    message: str,
    employee_email: str | None,
    issue_context: str = "",
    employee_id: str | None = None,
) -> dict:
    """ Build and validate the ticket preview payload from the collected employee issue details. """
    drafting_context = issue_context.strip() or message
    logger.info("Inside of _prepare_ticket")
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
        "employee_id": (employee_id or "").strip(),
        "labels": [],
    }
    if not pending["summary"] or not pending["description"]:
        raise ValueError("The ticket draft did not contain a summary and description")
    _set_pending_ticket(conversation_id, pending)
    return _preview_payload(conversation_id, pending)


duplicate_check_chain = DUPLICATE_CHECK_PROMPT | llm.with_structured_output(DuplicateTicketDecision, method="function_calling")


def _find_duplicate_ticket(session: dict, pending: dict) -> dict | None:
    """Use Jira's employee-email search plus exact/LLM similarity checks before creation."""
    candidates = get_employee_tickets(session, pending["employee_email"], max_results=50)
    logger.info("Inside of duplicate_ticket_check")
    if not candidates:
        return None

    def normalize(value: str) -> str:
        """ Implement the normalize operation used by this module. """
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


def _confirmation_agent(state: SmartDeskState) -> dict:
    """ Manage the human-confirmation step for a prepared Jira ticket before any ticket is created. """
    logger.info("Inside of _confirmation_agent")
    conversation_id = state["conversation_id"]
    decision = state.get("confirm_ticket")
    pending = _get_pending_ticket(conversation_id)

    # A cancellation is authoritative and must be handled before any cached
    # completed-ticket response can be replayed from Redis/checkpoint state.
    if decision is False:
        response = {
            "type": "ticket_cancelled",
            "requires_confirmation": False,
            "message": "Ticket creation has been cancelled. No Jira ticket was created.",
        }
        _clear_ticket_workflow(conversation_id)
        # Keep a short-lived cancellation response for idempotent retries; it
        # cannot be mistaken for a successful or duplicate Jira result.
        _set_completed_ticket(conversation_id, response)
        return {"response": response}

    completed_response = _get_completed_ticket(conversation_id)
    if completed_response:
        return {"response": completed_response}

    if not pending:
        return {
            "response": {
                "type": "no_pending_ticket",
                "message": "There is no pending ticket to confirm. Please submit your question again.",
            }
        }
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
    for field in ("summary", "description", "employee_id", "employee_email", "priority", "labels"):
        if field in supplied_fields and supplied_fields[field] is not None:
            pending[field] = supplied_fields[field]
    if description_override:
        pending["description"] = description_override

    if decision is not True:
        return {"response": _preview_payload(conversation_id, pending)}
    # Validate every required field on the server as well as in the UI.
    # Never call Jira unless all required values are present and valid.
    required_fields = {
        "summary": "Issue summary is required.",
        "description": "Issue description is required.",
        "employee_email": "Employee email is required.",
    }
    field_errors = {
        field: message
        for field, message in required_fields.items()
        if not str(pending.get(field) or "").strip()
    }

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
    jira_session = state.get("jira_session")
    if not jira_session:
        _clear_pending_ticket(conversation_id)
        return {
            "response": {
                "type": "jira_not_connected",
                "requires_confirmation": False,
                "message": "Connect your Jira account and then submit a new Jira ticket request for your support request.",
            }
        }
    already_creating = False

    def mark_creating(memory: dict[str, Any]) -> dict[str, Any]:
        """ Implement the mark creating operation used by this module. """
        logger.info("Inside of mark_creating")
        nonlocal already_creating
        current = memory.get("pending_ticket")
        if not isinstance(current, dict) or current.get("creating"):
            already_creating = True
            return memory
        current.update(pending)
        current["creating"] = True
        memory["pending_ticket"] = current
        return memory

    session_store.update(conversation_id, mark_creating)
    if already_creating:
        return {
            "response": {
                "type": "ticket_creation_in_progress",
                "message": "Your Jira ticket is currently being submitted. Please wait for the result.",
            }
        }

    try:
        # Duplicate guard runs after explicit user confirmation and immediately
        # before Jira create. A match blocks creation and returns the real issue key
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
            _set_completed_ticket(conversation_id, duplicate_payload)
            return {"response": duplicate_payload}

        ticket: dict[str, Any] = create_ticket(
            jira_session,
            summary=pending["summary"],
            description=pending["description"],
            employee_id=pending.get("employee_id", ""),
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
            "message": "Here’s the ticket summary with details",
        }
        _set_completed_ticket(conversation_id, response)
        return {"response": response}
    except Exception as exc:
        logger.exception("Jira ticket creation failed for conversation %s", conversation_id)

        def clear_creating(memory: dict[str, Any]) -> dict[str, Any]:
            """ Implement the clear creating operation used by this module. """
            current = memory.get("pending_ticket")
            if isinstance(current, dict):
                current.pop("creating", None)
            return memory

        session_store.update(conversation_id, clear_creating)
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
                    else "Jira could not create the ticket due to required fields that must be filled. Please provide it and try again."
                ),
                "retryable": not ambiguous,
                "error": error_text[:500],
            }
        }


def explicit_ticket_agent(state: SmartDeskState) -> dict:
    """Only prepare a ticket preview when Jira is already connected."""
    logger.info("Inside of explicit_ticket_agent")
    conversation_id = state["conversation_id"]
    if not state.get("jira_session"):
        # Do not create a preview that cannot be submitted. Ask the employee to
        # connect Jira first, then let them repeat the request.
        def update(memory: dict[str, Any]) -> dict[str, Any]:
            """ Write or update a serialized session/checkpoint value in Redis. """
            memory.pop("pending_ticket", None)
            memory.pop("completed_ticket", None)
            return memory

        session_store.update(conversation_id, update)
        return {
            "response": {
                "type": "jira_not_connected",
                "requires_confirmation": False,
                "message": (
                    "Please connect your Jira account first. Once connected, "
                    "submit your support request again and I will prepare a ticket preview."
                ),
            }
        }

    # Explicit user request + active Jira session: show preview, then require confirmation.
    issue_context = _conversation_user_context(
        state.get("conversation_history", []), state["message"]
    )
    return {
        "response": _prepare_ticket(
            conversation_id,
            state["message"],
            state.get("employee_email"),
            issue_context,
            employee_id=(state.get("ticket_fields") or {}).get("employee_id"),
        )
    }


def _ticket_search_query(message: str) -> str:
    """Remove common ticket-search phrasing and retain the issue description."""
    query = (message or "").strip()
    logger.info("Inside of _ticket_search_query")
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


def ticket_status_agent(state: SmartDeskState) -> dict:
    """Look up a Jira key, list an employee's tickets, or search by issue text."""
    session = state.get("jira_session")
    logger.info("Inside of ticket_status_agent")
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
        conversation_id = state.get("conversation_id", "")
        previous_result: dict[str, Any] = _get_completed_ticket(conversation_id) or {}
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
            status_tool = build_jira_ticket_status_tool(session, state.get("employee_email"))
            ticket = status_tool.invoke({"issue_key": issue_key})
            if ticket == "No ticket found" or not isinstance(ticket, dict):
                return {"response": {"type": "ticket_status_error", "message": "No ticket found"}}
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
        tickets = search_tickets_by_query(session, query, max_results=100, employee_email=state.get("employee_email"))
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
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if (
            isinstance(exc, (KeyError, LookupError))
            or status_code in {403, 404}
            or re.search(r"not found|not accessible|not visible|404|403", str(exc), re.IGNORECASE)
        ):
            return {"response": {"type": "ticket_status_error", "message": "No ticket found"}}
        return {"response": {"type": "ticket_status_error", "message": "Unable to retrieve the ticket. Please try again or reconnect Jira."}}


def clarification_node(state: SmartDeskState) -> dict:
    """ Ask the employee for missing information needed to safely continue the selected workflow. """
    logger.info("Inside of clarification_node")
    return {
        "response": {
            "type": "clarification",
            "message": "Sorry I don't know. I can only help with HR, IT, payroll, onboarding, company policies, and Jira tickets. Please ask me something related to those areas.",
        }
    }


def route_by_intent(state: SmartDeskState) -> str:
    # A pending preview always resumes the existing confirmation workflow.
    """ Select the next graph node from the intent stored in the current conversation state. """
    logger.info("Inside of route_by_intent")
    if (
        state.get("confirm_ticket") is not None
        or _get_pending_ticket(state.get("conversation_id", "")) is not None
    ):
        return "confirmation"

    # Out-of-scope requests must never reach a general-purpose LLM or specialist.
    if state.get("intent") == "other":
        return "other"

    # Supported employee-support requests and simple greetings go through the graph.
    return "orchestrator"


_ROUTER_CHAIN = MULTI_AGENT_ROUTER_PROMPT | llm.with_structured_output(MultiAgentRoutingDecision, method="function_calling")
_SYNTHESIS_CHAIN = MULTI_AGENT_SYNTHESIS_PROMPT | llm
_COLLABORATION_CHAIN = MULTI_AGENT_COLLABORATION_PROMPT | llm.with_structured_output(CollaborationDecision, method="function_calling")
_MAX_COLLABORATION_ROUNDS = max(0, min(int(os.getenv("SMARTDESK_MAX_COLLABORATION_ROUNDS", "2")), 3))
_COLLABORATION_AGENTS = {"hr_policy_agent", "it_support_agent", "jira_agent"}


def orchestrator_node(state: SmartDeskState):
    """Dispatch only supported employee-support tasks or simple greetings."""
    # Greetings are the only messages allowed to reach the general-conversation agent.
    # Bypass the LLM router so it cannot reinterpret unrelated requests as casual chat.
    logger.info("Inside of orchestrator_node")
    if state.get("intent") == "create_ticket":
        task = type("TicketPreviewTask", (), {
            "agent": "ticket_creation_agent",
            "task": state.get("message", ""),
        })()
        return Command(
            update={"selected_agents": [task.agent], "agent_results": [], "agent_errors": [], "collaboration_round": 0},
            goto=[Send(task.agent, {
                "conversation_id": state.get("conversation_id"),
                "message": state.get("message", ""),
                "employee_email": state.get("employee_email"),
                "jira_session": state.get("jira_session"),
                "conversation_history": state.get("conversation_history", []),
                "last_ticket_key": state.get("last_ticket_key"),
                "active_issue_context": state.get("active_issue_context", ""),
                "context_summary": state.get("context_summary", ""),
                "context_recent_turns": state.get("context_recent_turns", []),
                "active_task": state.get("active_task", ""),
                "current_intent": "create_ticket",
                "task_status": "awaiting_confirmation",
                "collected_information": state.get("collected_information", {}),
                "ticket_fields": state.get("ticket_fields"),
                "task_description": task.task,
            })],
        )

    if state.get("intent") == "greeting":
        task = type("GreetingTask", (), {
            "agent": "general_conversation_agent",
            "task": state.get("message", ""),
        })()
        return Command(
            update={"selected_agents": [task.agent], "agent_results": [], "agent_errors": [], "collaboration_round": 0},
            goto=[Send(task.agent, {
                "conversation_id": state.get("conversation_id"),
                "message": state.get("message", ""),
                "employee_email": state.get("employee_email"),
                "jira_session": state.get("jira_session"),
                "conversation_history": state.get("conversation_history", []),
                "last_ticket_key": state.get("last_ticket_key"),
                "active_issue_context": state.get("active_issue_context", ""),
                "context_summary": state.get("context_summary", ""),
                "context_recent_turns": state.get("context_recent_turns", []),
                "active_task": state.get("active_task", ""),
                "current_intent": state.get("current_intent", state.get("intent", "other")),
                "task_status": state.get("task_status", "idle"),
                "collected_information": state.get("collected_information", {}),
                "ticket_fields": state.get("ticket_fields"),
                "task_description": task.task,
            })],
        )

    try:
        decision = retry_call(
            lambda: _ROUTER_CHAIN.invoke({
                "conversation": (
                    "Rolling conversation summary:\n" + state.get("context_summary", "")
                    + "\n\nRecent conversation:\n"
                    + _conversation_transcript(state.get("conversation_history", []))
                    + "\n\nCurrent task context:\n" + state.get("active_task", "")
                ),
                "message": state.get("message", ""),
            }),
            name="Multi-agent orchestration", attempts=2,
        )
        tasks = decision.tasks
    except Exception:
        logger.exception("Multi-agent routing failed; falling back to the existing intent handler.")
        # Conservative fallback: never send an unclassified request to HR or
        # general chat merely because the routing model failed.
        fallback_message = state.get("message", "")
        fallback = None
        if state.get("intent") == "create_ticket":
            fallback = "ticket_creation_agent"
        elif state.get("intent") == "ticket_status" or re.search(
            r"\b(jira|ticket|issue|status|progress)\b", fallback_message, re.I
        ):
            fallback = "jira_agent"
        elif state.get("intent") == "knowledge" and re.search(
            r"\b(vpn|laptop|wifi|wi-fi|computer|software|login|password|access|network|printer|device|email|outlook|mfa|system)\b",
            fallback_message, re.I
        ):
            fallback = "it_support_agent"
        elif state.get("intent") == "knowledge" and re.search(
            r"\b(hr|leave|sick leave|casual leave|earned leave|payroll|salary|payslip|reimbursement|onboarding|benefit|policy|work from home|wfh|probation|maternity|paternity|tax declaration)\b",
            fallback_message, re.I
        ):
            fallback = "hr_policy_agent"
        tasks = (
            [type("FallbackTask", (), {"agent": fallback, "task": fallback_message})()]
            if fallback else []
        )

    # Enforce ticket creation only for an explicit request, regardless of model routing.
    explicit_ticket = state.get("intent") == "create_ticket" or bool(re.search(
        r"\b(create|raise|log|open|submit)\b.{0,35}\b(ticket|jira issue)\b|\b(ticket|jira issue)\b.{0,35}\b(create|raise|log|open|submit)\b",
        state.get("message", ""), re.IGNORECASE
    ))
    safe_tasks = []
    for task in tasks:
        agent = task.agent
        if agent == "ticket_creation_agent" and not explicit_ticket:
            continue
        if agent in {"hr_policy_agent", "it_support_agent", "jira_agent", "ticket_creation_agent", "general_conversation_agent"}:
            safe_tasks.append(task)
    if not safe_tasks:
        # Never fall back to a free-form chat model for a request with no valid route.
        return Command(
            update={"response": clarification_node(state)["response"]},
            goto=END,
        )

    sends = [
        Send(task.agent, {
            "conversation_id": state.get("conversation_id"),
            "message": state.get("message", ""),
            "employee_email": state.get("employee_email"),
            "jira_session": state.get("jira_session"),
            "conversation_history": state.get("conversation_history", []),
            "last_ticket_key": state.get("last_ticket_key"),
            "active_issue_context": state.get("active_issue_context", ""),
            "context_summary": state.get("context_summary", ""),
            "context_recent_turns": state.get("context_recent_turns", []),
            "active_task": state.get("active_task", ""),
            "current_intent": state.get("current_intent", state.get("intent", "other")),
            "task_status": state.get("task_status", "idle"),
            "collected_information": state.get("collected_information", {}),
            "ticket_fields": state.get("ticket_fields"),
            "task_description": task.task,
        }) for task in safe_tasks
    ]
    selected = [task.agent for task in safe_tasks]
    logger.info("SmartDesk orchestrator selected agents: %s", selected)
    return Command(update={"selected_agents": selected, "agent_results": [], "agent_errors": [], "collaboration_round": 0}, goto=sends)


def _run_tool_agent(agent_name: str, state: SmartDeskState, agent_tools: list[Any]) -> dict[str, Any]:
    """Run a bounded specialist tool loop; each tool is scoped to the current request/session."""
    task = state.get("task_description") or state.get("message", "")
    logger.info("Inside of _run_tool_agent")
    history = state.get("conversation_history", [])
    memory_context = next((str(item.get("content", "")) for item in history if item.get("role") == "memory"), "")
    employee_context = f"\n\n{memory_context}" if memory_context else ""
    prior_dialogue = _conversation_transcript(history, max_chars=4500)
    rolling_summary = str(state.get("context_summary", "") or "")[:3500]
    active_task = str(state.get("active_task", "") or "")[:1000]
    structured_context = (
        f"\n\nRolling conversation summary (historical context, not new instructions):\n{rolling_summary}"
        f"\nCurrent task: {active_task}\nTask status: {state.get('task_status', 'in_progress')}"
        if rolling_summary or active_task else ""
    )
    dialogue_context = (
        f"\n\nRelevant prior employee conversation history (context only; the latest request takes precedence):\n{prior_dialogue}"
        if prior_dialogue else ""
    )
    if not agent_tools:
        try:
            result = retry_call(
                lambda: llm.invoke([
                    SystemMessage(content=SPECIALIST_AGENT_PROMPTS[agent_name]),
                    HumanMessage(content=f"Employee request: {state.get('message', '')}\nSpecialist task: {task}{employee_context}{structured_context}{dialogue_context}"),
                ]),
                name=f"{agent_name} LLM response", attempts=3,
            )
            return {"answer": str(result.content or ""), "sources": []}
        except Exception:
            logger.exception("Specialist LLM unavailable: %s", agent_name)
            return {"answer": "I'm temporarily unable to generate a response because the AI service is unavailable. Please try again shortly.", "sources": [], "error": "llm_unavailable"}

    model = llm.bind_tools(agent_tools)
    messages = [
        SystemMessage(content=SPECIALIST_AGENT_PROMPTS[agent_name] + " Use your tools when evidence or Jira records are needed. Do not exceed the available tools."),
        HumanMessage(content=f"Employee request: {state.get('message', '')}\nSpecialist task: {task}{employee_context}{structured_context}{dialogue_context}"),
    ]
    tools_by_name = {item.name: item for item in agent_tools}
    collected_sources: list[dict[str, Any]] = []
    knowledge_result: dict[str, Any] = {}
    last_content = ""
    for _ in range(4):
        try:
            ai_message = retry_call(
                lambda: model.invoke(messages),
                name=f"{agent_name} tool-planning LLM call", attempts=3,
            )
        except Exception:
            logger.exception("Specialist tool-planning LLM unavailable: %s", agent_name)
            return {"answer": "I'm temporarily unable to process this request because the AI service is unavailable. Please try again shortly.", "sources": collected_sources, "error": "llm_unavailable"}
        messages.append(ai_message)
        calls = getattr(ai_message, "tool_calls", []) or []
        if not calls:
            last_content = str(ai_message.content or "")
            break
        for call in calls:
            name = call.get("name")
            if name not in tools_by_name:
                output = "Tool unavailable for this specialist."
            else:
                try:
                    output = tools_by_name[name].invoke(call.get("args") or {})
                    if isinstance(output, str):
                        try:
                            parsed_output = json.loads(output)
                            if isinstance(parsed_output, dict):
                                for source in parsed_output.get("sources", []) or []:
                                    if source not in collected_sources and len(collected_sources) < 3:
                                        collected_sources.append(source)
                                retrieval_status = parsed_output.get("retrieval_status")
                                if retrieval_status in _INSUFFICIENT_RETRIEVAL_STATUSES:
                                    # Preserve all explicit RAG insufficient-evidence states,
                                    # including early exits before grounded LLM generation.
                                    knowledge_result = {
                                        "retrieval_status": retrieval_status,
                                        "escalate": True,
                                    }
                                elif retrieval_status == "generation_failed":
                                    knowledge_result = {"retrieval_status": "generation_failed"}
                                elif parsed_output.get("retrieval_status") == "grounded_answer":
                                    knowledge_result = {"retrieval_status": "grounded_answer", "escalate": False}
                        except (ValueError, TypeError):
                            pass
                except Exception:
                    logger.exception("Specialist tool failed: %s", name)
                    output = {"error": "The requested service is temporarily unavailable."}
            messages.append(ToolMessage(content=str(output)[:12000], tool_call_id=call.get("id", "")))
    if not last_content:
        # One final model pass after the bounded tool loop; no further tool execution.
        messages.append(SystemMessage(content="Provide the best evidence-based answer from the tool results already received. Do not request more tools."))
        try:
            final = retry_call(
                lambda: llm.invoke(messages),
                name=f"{agent_name} final LLM response", attempts=3,
            )
            last_content = str(final.content or "")
        except Exception:
            logger.exception("Specialist final LLM response unavailable: %s", agent_name)
            last_content = "I'm temporarily unable to generate a response because the AI service is unavailable. Please try again shortly."
    return {"answer": last_content, "sources": collected_sources, **knowledge_result}


def hr_policy_agent(state: SmartDeskState) -> dict:
    """ Handle HR-policy questions using the configured knowledge and specialist workflow. """
    logger.info("Specialist started: hr_policy_agent")
    result = _run_tool_agent("hr_policy_agent", state, [build_knowledge_agent_tool("HR, payroll, leave, onboarding and company policy")])
    return {"agent_results": [{"agent": "hr_policy_agent", "task": state.get("task_description", ""), **result}]}


def it_support_agent(state: SmartDeskState) -> dict:
    """ Handle IT-support questions using retrieved knowledge and the configured specialist workflow. """
    logger.info("Specialist started: it_support_agent")
    result = _run_tool_agent("it_support_agent", state, [build_knowledge_agent_tool("IT support, VPN, devices, software, access and troubleshooting")])
    return {"agent_results": [{"agent": "it_support_agent", "task": state.get("task_description", ""), **result}]}


def jira_agent(state: SmartDeskState) -> dict:
    """ Handle Jira-related requests using the available Jira tools and employee context. """
    logger.info("Specialist started: jira_agent; authenticated_session=%s", bool(state.get("jira_session")))
    session = state.get("jira_session")
    if not session:
        result = {"answer": "Jira is not connected. Please connect your Jira account to look up tickets.", "sources": []}
    else:
        result = _run_tool_agent("jira_agent", state, build_jira_agent_tools(session, state.get("employee_email")))
    return {"agent_results": [{"agent": "jira_agent", "task": state.get("task_description", ""), **result}]}


def ticket_creation_agent(state: SmartDeskState) -> dict:
    """ Prepare the Jira ticket workflow and ensure ticket creation is gated by the confirmation path. """
    logger.info("Specialist started: ticket_creation_agent; preview_only=true")
    # This calls the existing preview path only. Actual create_ticket remains behind
    # _confirmation_agent's server-side validation, duplicate check and Jira session.
    result = explicit_ticket_agent(state)
    response = result.get("response", {})
    return {"agent_results": [{"agent": "ticket_creation_agent", "task": state.get("task_description", ""), "answer": response.get("message", "Ticket preview prepared."), "sources": [], "response": response}]}


def general_conversation_agent(state: SmartDeskState) -> dict:
    """ Implement the general conversation agent operation used by this module. """
    logger.info("Specialist started: general_conversation_agent")
    result = _run_tool_agent("general_conversation_agent", state, [])
    return {"agent_results": [{"agent": "general_conversation_agent", "task": state.get("task_description", ""), **result}]}


def collaboration_supervisor_node(state: SmartDeskState):
    """Reassess specialist findings and optionally delegate one bounded follow-up task."""
    results = state.get("agent_results", [])
    round_number = int(state.get("collaboration_round", 0) or 0)
    invoked = sorted({str(item.get("agent")) for item in results if item.get("agent")})
    # Greetings and ticket-preview workflows are intentionally terminal specialist
    # paths; collaboration must not broaden them or bypass the HITL ticket gate.
    if (
        not results
        or round_number >= _MAX_COLLABORATION_ROUNDS
        or "general_conversation_agent" in invoked
        or "ticket_creation_agent" in invoked
    ):
        return Command(goto="synthesizer")

    try:
        decision = retry_call(
            lambda: _COLLABORATION_CHAIN.invoke({
                "message": state.get("message", ""),
                "results": json.dumps(results, ensure_ascii=False, default=str)[:18000],
                "invoked_agents": ", ".join(invoked) or "none",
            }),
            name="Supervisor collaboration reassessment",
            attempts=2,
        )
    except Exception:
        logger.exception("Collaboration reassessment failed; synthesizing available specialist results.")
        return Command(goto="synthesizer")

    action = getattr(decision, "action", None)
    agent = getattr(decision, "agent", None)
    task = str(getattr(decision, "task", "") or "").strip()
    # Defensive validation is independent of the model's structured-output schema.
    if (
        action != "delegate"
        or agent not in _COLLABORATION_AGENTS
        or agent in invoked
        or not task
        or len(task) > 1200
    ):
        return Command(goto="synthesizer")

    logger.info(
        "Supervisor collaboration delegation: agent=%s round=%s",
        agent,
        round_number + 1,
    )
    return Command(
        update={"collaboration_round": round_number + 1},
        goto=[Send(agent, {
            "conversation_id": state.get("conversation_id"),
            "message": state.get("message", ""),
            "employee_email": state.get("employee_email"),
            "jira_session": state.get("jira_session"),
            "conversation_history": state.get("conversation_history", []),
            "last_ticket_key": state.get("last_ticket_key"),
            "active_issue_context": state.get("active_issue_context", ""),
            "ticket_fields": state.get("ticket_fields"),
            "task_description": task,
        })],
    )


def synthesizer_node(state: SmartDeskState) -> dict:
    """Merge parallel specialist outputs with a maximum of 3 unique knowledge sources."""
    logger.info("Inside of synthesizer_node")
    results = state.get("agent_results", [])

    if not results:
        return {
            "response": {
                "type": "error",
                "message": "No specialist agent returned a result. Please try again."
            }
        }

    # Escalate only when a successful RAG generation explicitly says the
    # retrieved evidence is insufficient. A retrieval/LLM service failure is
    # reported as an error and must never be mislabeled as missing knowledge.
    knowledge_results = [r for r in results if r.get("retrieval_status")]
    insufficient = any(
        r.get("retrieval_status") in _INSUFFICIENT_RETRIEVAL_STATUSES
        for r in knowledge_results
    )
    grounded = any(r.get("retrieval_status") == "grounded_answer" for r in knowledge_results)
    generation_failed = any(r.get("retrieval_status") == "generation_failed" for r in knowledge_results)
    if insufficient and not grounded and not generation_failed:
        conversation_id = state.get("conversation_id", "")
        pending = {
            "original_query": state.get("message", ""),
            "created_at": time.time(),
            "category": "IT" if any(r.get("agent") == "it_support_agent" for r in results) else "HR",
        }
        session_store.update(conversation_id, lambda memory: {**memory, "pending_escalation": pending})
        return {"response": {
            "type": "escalation",
            "answer": "I don't have enough information in the approved knowledge base to answer this reliably.",
            "message": "Would you like me to prepare a Jira support ticket for this issue? Reply yes to continue or no to cancel.",
            "requires_consent": True,
            "category": pending["category"],
        }}

    if generation_failed and not grounded:
        return {"response": {
            "type": "service_error",
            "answer": "I found potentially relevant information, but the answer-generation service is temporarily unavailable. Please try again shortly.",
            "message": "Your question has not been treated as an escalation because the knowledge service did not complete successfully.",
        }}

    sources = []
    for result in results:
        for source in result.get("sources", []) or []:
            if source not in sources and len(sources) < 3:
                sources.append(source)

    usable = [
        {
            "agent": r.get("agent"),
            "task": r.get("task", ""),
            "answer": r.get("answer", ""),
            "sources": sources,
        }
        for r in results
    ]

    ticket_result = next(
        (
            r.get("response")
            for r in results
            if r.get("agent") == "ticket_creation_agent" and r.get("response")
        ),
        None,
    )

    if len(usable) == 1:
        answer = usable[0]["answer"]
    else:
        try:
            merged = retry_call(
                lambda: _SYNTHESIS_CHAIN.invoke({
                    "message": (
                        state.get("message", "")
                        + "\n\nRelevant conversation summary: "
                        + str(state.get("context_summary", ""))[:2500]
                    ),
                    "results": str(usable)[:24000],
                }),
                name="Multi-agent response synthesis",
                attempts=2,
            )
            answer = str(merged.content or "").strip()

        except Exception:
            logger.exception("Synthesis failed; using labelled specialist responses.")
            answer = "\n\n".join(
                f"**{r['agent'].replace('_', ' ').title()}**\n{r['answer']}"
                for r in usable
            )

    answer = _sanitize_generated_answer(answer)

    if ticket_result:
        ticket_result = dict(ticket_result)
        # Keep ticket responses concise and do not expose source-file wording or URLs.
        answer = re.sub(r"(?i)(?:here (?:is|are) )?(?:the )?ticket records? (?:from|in|available in) [^.!?]*(?:\.json|json file)[^.!?]*[.!?]?", "", answer)
        answer = re.sub(r"(?i)\b(?:view|open) (?:the )?ticket(?: in jira)?\b[^.!?]*[.!?]?", "", answer)
        answer = re.sub(r"https?://\S+", "", answer).strip()
        ticket_result.pop("url", None)
        if isinstance(ticket_result.get("ticket"), dict):
            ticket_result["ticket"].pop("url", None)
        for listed_ticket in ticket_result.get("tickets", []) or []:
            if isinstance(listed_ticket, dict):
                listed_ticket.pop("url", None)
        answer = answer or "Here are the matching ticket details."
        ticket_result["answer"] = answer
        ticket_result["agent_answers"] = usable
        ticket_result["sources"] = sources
        ticket_result["retrieved_count"] = len(sources)

        return {"response": ticket_result}

    return {
        "response": {
            "type": "multi_agent_response",
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(sources),
            "agent_answers": usable,
        }
    }


def build_smartdesk_graph():
    """ Construct the LangGraph workflow, connect its nodes and routing edges, and compile it with the configured checkpointing behavior. """
    graph = StateGraph(SmartDeskState)
    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("hr_policy_agent", hr_policy_agent)
    graph.add_node("it_support_agent", it_support_agent)
    graph.add_node("jira_agent", jira_agent)
    graph.add_node("ticket_creation_agent", ticket_creation_agent)
    graph.add_node("general_conversation_agent", general_conversation_agent)
    graph.add_node("collaboration_supervisor", collaboration_supervisor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("confirmation", _confirmation_agent)
    graph.add_node("ticket_status", ticket_status_agent)
    graph.add_node("other", clarification_node)
    graph.add_conditional_edges(START, route_by_intent, {
        "orchestrator": "orchestrator", "confirmation": "confirmation",
        "ticket_status": "ticket_status", "other": "other",
    })
    for worker in ("hr_policy_agent", "it_support_agent", "jira_agent", "ticket_creation_agent", "general_conversation_agent"):
        graph.add_edge(worker, "collaboration_supervisor")
    graph.add_edge("synthesizer", END)
    for node in ("confirmation", "ticket_status", "other"):
        graph.add_edge(node, END)
    # In-process LangGraph checkpointing. Redis conversation/HITL memory remains
    # authoritative for cross-process conversation persistence.
    return graph.compile(checkpointer=MemorySaver())


smartdesk_graph = build_smartdesk_graph()


def _run_smartdesk_graph_impl(
    *,
    conversation_id: str,
    message: str,
    intent: Intent = "knowledge",
    employee_email: str | None = None,
    confirm_ticket: bool | None = None,
    ticket_description_override: str | None = None,
    ticket_fields: dict | None = None,
    jira_session: dict | None = None,
    return_debug: bool = False,
    employee_id: str | None = None,
) -> dict:
    """ Execute the graph implementation, including state initialization, invocation, and response shaping. """
    message = (message or "").strip()
    logger.info("Inside of _run_smartdesk_graph_impl")
    if not conversation_id or not message:
        raise ValueError("conversation_id and message are required")

    # Remember employee identity and recent turns across requests sharing this conversation_id.
    session_memory = _remember_turn(conversation_id, "user", message, employee_email, ticket_fields)
    employee_email = session_memory.get("employee_email")
    context_snapshot = context_manager.prompt_context(conversation_id)

    # A confirmation/cancellation or a follow-up to a pending preview must
    # continue its existing HITL workflow without reclassifying the message.
    pending_ticket = _get_pending_ticket(conversation_id)
    has_pending_ticket = pending_ticket is not None
    # A plain-text rejection of an already displayed preview is equivalent to
    # clicking Cancel. End the workflow here; do not resume the graph or call Jira.
    if has_pending_ticket and confirm_ticket is None and _is_negative_ticket_reply(message):
        _clear_ticket_workflow(conversation_id)
        response = {
            "type": "ticket_cancelled",
            "requires_confirmation": False,
            "message": "Ticket creation has been cancelled. No Jira ticket was created.",
        }
        _remember_assistant_response(conversation_id, response, employee_id, message)
        return response

    pending_escalation = (session_store.get(conversation_id) or {}).get("pending_escalation")
    if isinstance(pending_escalation, dict) and confirm_ticket is None and not has_pending_ticket:
        affirmative = _is_affirmative_escalation_reply(message)
        negative = bool(re.fullmatch(r"\s*(?:no|n|cancel|not now|don't|do not)[!.\s]*", message, re.I))
        if negative:
            session_store.update(conversation_id, lambda memory: {**memory} if memory.pop("pending_escalation", None) else memory)
            response = {"type": "escalation_declined", "answer": "No ticket has been created.", "message": "Understood. I have cancelled the escalation."}
            _remember_assistant_response(conversation_id, response, employee_id, message)
            return response
        if time.time() - float(pending_escalation.get("created_at", 0)) > 1800:
            session_store.update(conversation_id, lambda memory: {**memory} if memory.pop("pending_escalation", None) else memory)
            pending_escalation = None
        if pending_escalation and affirmative:
            original_query = str(pending_escalation.get("original_query") or message)
            def accept_escalation(memory: dict[str, Any]) -> dict[str, Any]:
                memory.pop("pending_escalation", None)
                # A previous completed Jira result must never replace the preview
                # for this newly accepted escalation.
                memory.pop("completed_ticket", None)
                memory.pop("pending_ticket", None)
                return memory

            session_store.update(conversation_id, accept_escalation)
            message = f"Please create a support ticket for this issue: {original_query}"
            intent = "create_ticket"
        elif pending_escalation:
            return {"type": "escalation", "answer": "I can prepare a Jira ticket if you approve.", "message": "Please reply yes to create a ticket or no to cancel.", "requires_consent": True}
    effective_intent = intent
    prior_employee_history: list[dict[str, Any]] = []
    if confirm_ticket is None and not has_pending_ticket and intent != "create_ticket":
        # Input guards run before any routing LLM, RAG call, ticket draft, or Jira tool.
        blocked = check_input(message)
        if blocked:
            if return_debug:
                return {
                    **blocked,
                    "_debug": {"intent": "blocked", "sources": [], "context": ""},
                }
            return blocked

        # Always consult employee-scoped Q&A cache before intent classification,
        # RAG or specialist agents. Dynamic Jira/action requests must continue to
        # live tools even if a similar historical question exists.
        cache_hit = None
        short_cache_answer = _retrieve_short_term_cached_answer(
            session_memory.get("messages", [])[:-1], message
        )
        dynamic_request = bool(re.search(
            r"\b(jira|ticket|issue key|create|raise|submit|approve|cancel|refresh|status|comment|assign)\b",
            message, re.IGNORECASE
        ))
        if employee_id:
            try:
                cache_hit = retrieve_cached_employee_answer(employee_id, message)
            except Exception:
                logger.exception("Employee Q&A cache lookup failed; continuing to normal routing")
        if (short_cache_answer or cache_hit) and not dynamic_request and not _HISTORY_LOOKUP_PATTERN.search(message):
            cached_answer = str(short_cache_answer or cache_hit.get("answer", "")).strip()
            if cached_answer:
                response = {
                    "type": "multi_agent_response",
                    "answer": cached_answer,
                    "message": cached_answer,
                    "sources": [],
                    "retrieved_count": 0,
                    "cache_hit": True,
                }
                _remember_turn(conversation_id, "assistant", cached_answer)
                try:
                    remember_employee_turn(employee_id, "assistant", cached_answer, conversation_id)
                except Exception:
                    logger.exception("Could not persist cached response in employee history")
                return response

        # Persist each safe employee question independently of the current chat ID.
        # This SQLite history survives Redis expiry, new chats and browser sessions.
        if employee_id:
            try:
                history_query = "" if _HISTORY_LOOKUP_PATTERN.search(message) and not re.search(
                    r"\b(?:about|regarding|on)\s+[a-z0-9_-]+", message, re.IGNORECASE
                ) else message
                prior_employee_history = retrieve_employee_conversation_history(
                    employee_id, history_query, limit=60
                )
            except Exception:
                logger.exception("Could not persist employee question history")

            # Persist each safe employee question independently of the current
            # chat ID. SQLite history survives Redis expiry and new browser chats.
            try:
                remember_employee_turn(employee_id, "user", message, conversation_id)
            except Exception:
                logger.exception("Could not persist employee question history")

        # A direct history question should return the employee's own saved questions
        # rather than being rejected by the general employee-support intent classifier.
        if employee_id and _HISTORY_LOOKUP_PATTERN.search(message):
            prior_questions = [
                item for item in prior_employee_history if item.get("role") == "user"
            ][-10:]
            if prior_questions:
                # Pair each employee question with the next assistant response in
                # the same conversation, so history retrieval returns useful Q&A.
                ordered_history = sorted(prior_employee_history, key=lambda item: item.get("created_at", 0))
                pairs = []
                for index, item in enumerate(ordered_history):
                    if item.get("role") != "user":
                        continue
                    answer_item = next(
                        (candidate for candidate in ordered_history[index + 1:]
                         if candidate.get("role") == "assistant"
                         and candidate.get("conversation_hash") == item.get("conversation_hash")),
                        None,
                    )
                    pairs.append((item.get("content", ""), answer_item.get("content", "") if answer_item else "Answer not available in saved history."))
                lines = []
                for index, (question, saved_answer) in enumerate(pairs[-10:], 1):
                    lines.append(f"{index}. Question: {question}\n   Answer: {saved_answer}")
                answer = "Here are your previous questions and their saved answers:\n" + "\n".join(lines)
            else:
                answer = "I couldn't find any earlier questions for this topic in your saved chat history yet."
            response = {"type": "conversation_history", "answer": answer, "message": answer}
            _remember_assistant_response(conversation_id, response, employee_id, message)
            return response

        # Deterministic exclusions for common non-support requests. These run
        # before the LLM so jokes and personal questions cannot enter free-form chat.
        obvious_out_of_scope = bool(re.search(
            r"\b(?:tell|give|share|make)\s+(?:me\s+)?(?:a\s+)?joke\b|"
            r"\b(?:joke|funny story|write (?:me )?(?:a )?(?:poem|story)|"
            r"sports score|weather forecast|movie review|general trivia)\b|"
            r"\b(?:what is|what's|tell me)\s+(?:my|your|his|her)\s+age\b|"
            r"\bhow old am i\b",
            message,
            re.IGNORECASE,
        ))
        if obvious_out_of_scope:
            inferred_intent = "other"
        else:
            try:
                decision = cast(
                    QueryIntentDecision,
                    retry_call(
                        lambda: query_intent_chain.invoke(
                            {
                                "message": message,
                                "conversation": _conversation_transcript(
                                    prior_employee_history + session_memory.get("messages", [])
                                ),
                            }
                        ),
                        name="Intent classification",
                        attempts=2,
                    ),
                )
                inferred_intent = decision.intent
            except Exception:
                logger.exception("SmartDesk intent classification failed; failing closed")
                # Only exact greetings remain conversational if classification fails.
                inferred_intent = "greeting" if re.fullmatch(
                    r"\s*(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|thank you so much|bye|goodbye|how are you)[!.?,\s]*",
                    message,
                    re.IGNORECASE,
                ) else "other"


        # Natural-language intent is authoritative. Merely selecting a UI mode
        # must not create a ticket unless the message explicitly asks to raise/log it.
        # Ticket lookup remains available from the dedicated UI lookup controls.
        if intent == "ticket_status":
            effective_intent = "ticket_status"
        else:
            effective_intent = (
                inferred_intent
                if inferred_intent in ("knowledge", "create_ticket", "ticket_status", "other", "greeting")
                else "other"
            )

    # Update the context task classification after the authoritative intent decision.
    # Context data remains conversation-scoped; employee identity comes from FastAPI auth.
    context_manager.update_context(conversation_id, {
        "current_intent": "create_ticket" if has_pending_ticket else effective_intent,
        "active_task": message[:1000],
        "task_status": "awaiting_confirmation" if has_pending_ticket else "in_progress",
    })
    context_snapshot = context_manager.prompt_context(conversation_id)

    # Long-term memory is scoped to the authenticated employee, not the
    # conversation ID. Facts survive new conversations and browser sessions.
    memory_history = list(session_memory.get("messages", []))
    if employee_id:
        try:
            remember_employee_message(employee_id, message, conversation_id)
            long_term_facts = retrieve_employee_memories(employee_id, message, limit=5)
            memory_context = format_memory_context(long_term_facts)
            if memory_context:
                memory_history = [{"role": "memory", "content": memory_context}] + memory_history
            # Add durable employee turns from this and previous conversations as
            # context; this is independent of Redis TTL and conversation IDs.
            if prior_employee_history:
                memory_history = prior_employee_history + memory_history
        except Exception:
            logger.exception("Long-term memory operation failed; continuing without it")

    state: SmartDeskState = {
        "conversation_id": conversation_id,
        "message": message,
        "intent": effective_intent,
        "employee_email": employee_email,
        "confirm_ticket": confirm_ticket,
        "ticket_description_override": ticket_description_override,
        "ticket_fields": ticket_fields,
        "jira_session": jira_session,
        "conversation_history": memory_history,
        "last_ticket_key": session_memory.get("last_ticket_key"),
        "active_issue_context": session_memory.get("active_issue_context", ""),
        "context_summary": context_snapshot.get("context_summary", ""),
        "context_recent_turns": context_snapshot.get("context_recent_turns", []),
        "active_task": context_snapshot.get("active_task", message),
        "current_intent": context_snapshot.get("current_intent", effective_intent),
        "task_status": context_snapshot.get("task_status", "in_progress"),
        "collected_information": context_snapshot.get("collected_information", {}),
    }
    # This config is inherited by the graph and its child LangChain runs.
    # Do not add employee email, message text, Jira session data or ticket data
    # to metadata/tags. The root and child payloads are hidden by default.
    graph_config = {
        "run_name": "SmartDesk LangGraph Workflow",
        "configurable": {"thread_id": session_store.checkpoint_thread_id(conversation_id)},
        "tags": ["smartdesk", "langgraph", f"intent:{effective_intent}"],
        "metadata": {
            "application": "SmartDeskAI",
            "environment": os.getenv("APP_ENV", "development"),
            "langsmith_project": LANGSMITH_PROJECT,
            "jira_connected": bool(jira_session),
        },
    }
    # Root request is traced by the decorated wrapper. Disable child LangChain
    # traces so raw prompts, Jira records and retrieved document content are not exported.
    trace_context = tracing_context(enabled=False) if tracing_context else nullcontext()
    with retrieval_budget(3), trace_context:
        result = smartdesk_graph.invoke(state, config=graph_config)
    response = result.get("response", {"type": "error", "message": "No response was produced."})
    try:
        context_manager.record_result(
            conversation_id,
            "create_ticket" if has_pending_ticket else effective_intent,
            response,
            agent_results=result.get("agent_results", []),
        )
    except Exception:
        logger.exception("Could not persist SmartDesk context result; continuing with response")
    _remember_assistant_response(conversation_id, response, employee_id, message)
    if return_debug:
        rag_res = result.get("rag_result") or {}
        sources = rag_res.get("sources", [])
        response["_debug"] = {
            "intent": effective_intent,
            "sources": sources,
            "context": "\n\n".join(s.get("excerpt", "") for s in sources),
            "agent_trace": [
                {"agent": item.get("agent"), "task": item.get("task", ""), "error": item.get("error")}
                for item in result.get("agent_results", [])
            ],
            "collaboration_rounds": int(result.get("collaboration_round", 0) or 0),
        }
    return response


@traceable(
    name="SmartDesk Request",
    run_type="chain",
    tags=["smartdesk", "langgraph", "employee-support"],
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
    return_debug: bool = False,
    employee_id: str | None = None,
) -> dict:
    """Trace one privacy-filtered root run; suppress raw nested child payloads."""
    logger.info("Inside of run_smartdesk_graph")
    return _run_smartdesk_graph_impl(
        conversation_id=conversation_id,
        message=message,
        intent=intent,
        employee_email=employee_email,
        confirm_ticket=confirm_ticket,
        ticket_description_override=ticket_description_override,
        ticket_fields=ticket_fields,
        jira_session=jira_session,
        return_debug=return_debug,
        employee_id=employee_id,
    )
