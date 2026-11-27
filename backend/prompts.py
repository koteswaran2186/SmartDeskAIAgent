"""Structured output schemas and prompt templates for SmartDesk orchestration."""

from __future__ import annotations

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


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
- ticket_status: asks for an existing Jira tickets, ticket key, status, progress, search, or list of tickets by employee email/issue description.
- other: unrelated or unclear request that does not fit the above.
A problem statement alone is a knowledge/troubleshooting request unless the user explicitly asks to raise a ticket.
Do not classify a greeting as knowledge. Return only the structured intent.""",
        ),
        ("human", "Recent conversation:\n{conversation}\n\nLatest user message: {message}"),
    ]
)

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
        ("human", "Employee request: {question}\nJira data: {ticket_data}"),
    ]
)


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
