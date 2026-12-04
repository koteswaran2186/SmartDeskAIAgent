"""FastAPI entry point for the employee support agent."""
import warnings
from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr, Field

from backend import employee_auth, jira_auth
from backend.config import get_logger
from backend.data import collection_count, load_all_files
from backend.graph import run_smartdesk_graph
from backend.session_store import session_store
from backend.long_term_memory import (
    initialize_memory_store, list_employee_memories, delete_employee_memory,
)
from backend.tracing import tracing_status

warnings.filterwarnings(
    "ignore",
    message="Pydantic serializer warnings",
    category=UserWarning,
)
logger = get_logger("main")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Implement the lifespan operation used by this module. """
    logger.info("Starting SmartDesk AI Agent FastAPI application.")
    try:
        initialize_memory_store()
        logger.info("Employee long-term memory store initialized.")
    except Exception:
        logger.exception("Employee long-term memory initialization failed.")
    try:
        count_before = collection_count()
        logger.info(
            "Synchronizing knowledge-base JSON files into ChromaDB (existing records: %d).",
            count_before,
        )
        processed = load_all_files()
        count_after = collection_count()
        logger.info(
            "Knowledge-base synchronization complete: processed=%d, collection_count=%d.",
            processed,
            count_after,
        )
        if count_after == 0:
            logger.error(
                "Knowledge base is empty. Verify that project-level dataset/*.json files exist "
                "and contain Question/Answer records."
            )
    except Exception:
        logger.exception("Knowledge-base initialization failed.")
    yield


app = FastAPI(
    title="SmartDesk AI Agent",
    version="2.0.0",
    description="Parallel LangGraph multi-agent employee support with grounded RAG and human-confirmed Jira issue creation.",
    lifespan=lifespan,
)


class EmployeeLoginRequest(BaseModel):
    """ Implement the EmployeeLoginRequest operation used by this module. """
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=1024)


class ChatRequest(BaseModel):
    """ Implement the ChatRequest operation used by this module. """
    conversation_id: str | None = None
    message: str = Field(min_length=1, max_length=10000)
    intent: Literal["knowledge", "create_ticket", "ticket_status", "other"] = "knowledge"
    employee_email: EmailStr | None = None
    # None = normal query/preview; True = explicit confirm; False = explicit cancel.
    confirm_ticket: bool | None = None
    ticket_description_override: str | None = Field(default=None, max_length=12000)
    ticket_fields: dict | None = None


@app.get("/health")
def health():
    """ Expose the backend health endpoint and basic service availability information. """
    redis_ok = False
    try:
        redis_ok = session_store.ping()
    except Exception:
        logger.exception("Redis health check failed")
    try:
        count = collection_count()
        chroma_ok = True
    except Exception:
        logger.exception("Chroma health check failed")
        count, chroma_ok = 0, False
    dependencies_ok = redis_ok and chroma_ok
    return {
        "status": "ok" if dependencies_ok else "degraded",
        "orchestration": "LangGraphMultiAgent+ParallelSend+JiraHITL",
        "retrieval_strategy": "hybrid_bm25_dense_rrf",
        "knowledge_collection_count": count,
        "dependencies": {
            "redis": "ok" if redis_ok else "unavailable",
            "chromadb": "ok" if chroma_ok else "unavailable",
        },
        "observability": {"provider": "LangSmith", **tracing_status()},
    }


@app.get("/graph")
def graph_definition():
    """ Expose a readable representation of the compiled graph for diagnostics. """
    logger.info("Inside of graph_definition")
    return {
        "format": "mermaid",
        "diagram": (
            "flowchart TD\n"
            " A[Employee Query] --> B[Guardrails + Context] --> C[SmartDesk Orchestrator]\n"
            " C -->|Send parallel tasks| D[HR / Policy Agent]\n"
            " C -->|Send parallel tasks| E[IT Support Agent]\n"
            " C -->|Send parallel tasks| F[Jira Agent]\n"
            " C -->|Explicit ticket request only| G[Ticket Creation Agent: Preview]\n"
            " C -->|General chat| H[General Conversation Agent]\n"
            " D --> I[Response Synthesizer]\n E --> I\n F --> I\n G --> I\n H --> I\n"
            " I --> J[SmartDesk Response]\n G --> K{Employee Confirmation?}\n"
            " K -->|Cancel| L[No Jira Issue Created]\n K -->|Confirm| M[Duplicate Check + Authorized Jira Create]"
        ),
    }


@app.post("/api/auth/login")
def employee_login(payload: EmployeeLoginRequest, response: Response):
    """ Authenticate an employee and establish the employee session cookie. """
    logger.info("Inside of employee_login")
    try:
        if employee_auth.login_is_rate_limited(payload.username):
            raise HTTPException(status_code=429, detail="Too many sign-in attempts. Please wait 15 minutes and try again.")
        user = employee_auth.authenticate(payload.username, payload.password)
        if not user:
            employee_auth.record_login_failure(payload.username)
            raise HTTPException(status_code=401, detail="Invalid employee username or password.")
        employee_auth.clear_login_failures(payload.username)
        token = employee_auth.create_session(user)
        employee_auth.set_session_cookie(response, token)
        return {"authenticated": True, "employee": user}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Employee login failed")
        raise HTTPException(status_code=503, detail="Employee authentication service is temporarily unavailable.") from exc


@app.get("/api/auth/me")
def employee_me(request: Request):
    """ Return the identity associated with the current employee session. """
    logger.info("Inside of employee_me")
    user = employee_auth.require_employee(request)
    return {"authenticated": True, "employee": user}


@app.post("/api/auth/logout")
def employee_logout(request: Request, response: Response):
    """ Invalidate the current employee session and clear its browser cookie. """
    logger.info("Inside of employee_logout")
    employee = employee_auth.require_employee(request)
    employee_auth.clear_session(request, response)
    # Disconnect the Jira session too, so another employee using this browser
    # cannot inherit the previous employee's Jira connection.
    jira_auth.disconnect(request, str(employee.get("username", "")))
    response.delete_cookie(
        jira_auth.COOKIE_NAME,
        httponly=True,
        secure=jira_auth.COOKIE_SECURE,
        samesite="lax",
        path="/",
    )
    return {"authenticated": False, "message": "Employee signed out"}


@app.get("/api/jira/login")
def jira_login(request: Request):
    """ Start the employee-authorized Jira OAuth connection and redirect to Atlassian. """
    logger.info("Inside of jira_login")
    employee = employee_auth.require_employee(request)
    return jira_auth.start_login(request, str(employee.get("username", "")))


@app.get("/api/jira/callback")
def jira_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    """ Handle the Atlassian OAuth redirect and complete Jira account connection. """
    logger.info("Inside of jira_callback")
    employee = employee_auth.require_employee(request)
    if error:
        logger.warning("Jira OAuth authorization was not completed: %s", error)
        raise HTTPException(
            status_code=400,
            detail="Jira authorization was cancelled or denied. You can try connecting again.",
        )
    if not code or not state:
        raise HTTPException(status_code=400, detail="Atlassian callback is missing code or state.")
    sid, _ = jira_auth.finish_login(code, state, request, str(employee.get("username", "")))
    response = RedirectResponse(f"{jira_auth.FRONTEND_URL}?jira=connected")
    response.set_cookie(
        jira_auth.COOKIE_NAME,
        sid,
        httponly=True,
        secure=jira_auth.COOKIE_SECURE,
        samesite="lax",
        max_age=jira_auth.COOKIE_TTL,
        path="/",
    )
    return response


@app.get("/api/jira/status")
def jira_status(request: Request):
    """ Report whether the current employee has a connected Jira session. """
    logger.info("Inside of jira_status")
    employee = employee_auth.require_employee(request)
    session = jira_auth.get_session(request, str(employee.get("username", "")))
    return {
        "connected": bool(session),
        "site_name": session.get("site_name") if session else None,
        "site_url": session.get("site_url") if session else None,
    }


@app.post("/api/jira/logout")
def jira_logout(request: Request, response: Response):
    """ Disconnect the current employee’s Jira OAuth session. """
    logger.info("Inside of jira_logout")
    employee = employee_auth.require_employee(request)
    jira_auth.disconnect(request, str(employee.get("username", "")))
    response.delete_cookie(
        jira_auth.COOKIE_NAME,
        httponly=True,
        secure=jira_auth.COOKIE_SECURE,
        samesite="lax",
        path="/",
    )
    return {"connected": False, "message": "Jira disconnected"}


@app.get("/api/memory")
def get_employee_memory(request: Request):
    """ Implement the get employee memory operation used by this module. """
    logger.info("Inside of get_employee_memory")
    employee = employee_auth.require_employee(request)
    employee_id = str(employee.get("employee_id") or employee.get("username") or "")
    try:
        return {"memories": list_employee_memories(employee_id)}
    except Exception as exc:
        logger.exception("Could not retrieve employee long-term memory")
        raise HTTPException(status_code=503, detail="Memory service is temporarily unavailable.") from exc


@app.delete("/api/memory/{memory_id}")
def delete_employee_memory_item(memory_id: int, request: Request):
    """ Implement the delete employee memory item operation used by this module. """
    logger.info("Inside of delete_employee_memory_item")
    employee = employee_auth.require_employee(request)
    employee_id = str(employee.get("employee_id") or employee.get("username") or "")
    try:
        deleted = delete_employee_memory(employee_id, memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory item not found.")
        return {"deleted": True, "memory_id": memory_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not delete employee long-term memory")
        raise HTTPException(status_code=503, detail="Memory service is temporarily unavailable.") from exc


@app.delete("/api/memory")
def clear_employee_memory(request: Request):
    """ Implement the clear employee memory operation used by this module. """
    logger.info("Inside of clear_employee_memory")
    employee = employee_auth.require_employee(request)
    employee_id = str(employee.get("employee_id") or employee.get("username") or "")
    try:
        deleted = delete_employee_memory(employee_id)
        return {"deleted": True, "count": deleted}
    except Exception as exc:
        logger.exception("Could not clear employee long-term memory")
        raise HTTPException(status_code=503, detail="Memory service is temporarily unavailable.") from exc


@app.post("/chat")
def chat(request: ChatRequest, http_request: Request):
    """ Accept an employee chat message, invoke the conversation workflow, and return its response payload. """
    logger.info("Inside of chat")
    employee = employee_auth.require_employee(http_request)
    client_conversation_id = request.conversation_id or str(uuid4())
    # Namespace conversation memory by authenticated username so one employee
    # cannot read or continue another employee's Redis conversation.
    conversation_id = f"employee:{employee['username']}:{client_conversation_id}"
    try:
        result = run_smartdesk_graph(
            conversation_id=conversation_id,
            message=request.message,
            intent=request.intent,
            # The authenticated account is authoritative; never trust an email
            # supplied by the browser or typed into a ticket preview.
            employee_email=str(employee["email"]),
            employee_id=str(employee.get("employee_id") or employee.get("username") or ""),
            confirm_ticket=request.confirm_ticket,
            ticket_description_override=request.ticket_description_override,
            # Authenticated employee identity is authoritative. Ignore any
            # employee ID/email submitted by the browser.
            ticket_fields={
                **(request.ticket_fields or {}),
                "employee_id": str(employee.get("employee_id") or ""),
                "employee_email": str(employee["email"]),
            },
            jira_session=jira_auth.get_session(http_request, str(employee.get("username", ""))),
        )
        result["conversation_id"] = client_conversation_id
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except TimeoutError as exc:
        logger.warning("SmartDesk dependency timeout for conversation %s: %s", conversation_id, exc)
        raise HTTPException(
            status_code=503,
            detail="A required service timed out. Please try again shortly.",
            headers={"Retry-After": "2"},
        ) from exc
    except Exception as exc:
        logger.exception("SmartDesk chat request failed for conversation %s", conversation_id)
        raise HTTPException(
            status_code=503,
            detail="SmartDesk is temporarily unable to process this request. Please try again shortly.",
            headers={"Retry-After": "2"},
        ) from exc
