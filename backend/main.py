"""FastAPI entry point for the employee support agent."""

from contextlib import asynccontextmanager
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, EmailStr, Field

from backend import jira_auth
from backend.config import logger
from backend.data import collection_count, load_all_files
from backend.graph import run_smartdesk_graph
from backend.session_store import session_store
from backend.tracing import tracing_status


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        count = collection_count()
        if count == 0:
            logger.warning("Knowledge collection is empty; running first-time ingestion.")
            logger.info("Ingestion processed %d records.", load_all_files())
        else:
            logger.info("Using existing Chroma collection with %d records.", count)
    except Exception:
        logger.exception("Knowledge-base initialization failed.")
    yield


app = FastAPI(
    title="SmartDesk AI Agent",
    version="1.3.0",
    description="Hybrid RAG with human-confirmed Jira issue creation.",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str = Field(min_length=1)
    intent: Literal["knowledge", "create_ticket", "ticket_status", "other"] = "knowledge"
    employee_email: EmailStr | None = None
    # None = normal query/preview; True = explicit confirm; False = explicit cancel.
    confirm_ticket: bool | None = None
    ticket_description_override: str | None = None
    ticket_fields: dict | None = None


@app.get("/health")
def health():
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
        "orchestration": "KnowledgeRAG+JiraHITL",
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
    return {
        "format": "mermaid",
        "diagram": (
            "flowchart TD\n"
            " A[User Query] --> B[Chroma Dense + BM25 Retrieval] --> C{Evidence sufficient?}\n"
            " C -->|Yes| D[LLM Grounded Answer] --> E[Return Answer]\n"
            " C -->|No| F[LLM Ticket Draft] --> G[Collect Employee Email] --> H[Show Preview]\n"
            " H --> I{User Confirmation?}\n"
            " I -->|No| J[Cancel]\n I -->|Yes| K[Jira REST API] --> L[Return Issue Key + URL]"
        ),
    }


@app.get("/api/jira/login")
def jira_login(request: Request):
    return jira_auth.start_login(request)


@app.get("/api/jira/callback")
def jira_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    if error:
        logger.warning("Jira OAuth authorization was not completed: %s", error)
        raise HTTPException(
            status_code=400,
            detail="Jira authorization was cancelled or denied. You can try connecting again.",
        )
    if not code or not state:
        raise HTTPException(status_code=400, detail="Atlassian callback is missing code or state.")
    sid, site = jira_auth.finish_login(code, state, request)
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
    session = jira_auth.get_session(request)
    return {
        "connected": bool(session),
        "site_name": session.get("site_name") if session else None,
        "site_url": session.get("site_url") if session else None,
    }


@app.post("/api/jira/logout")
def jira_logout(request: Request, response: Response):
    jira_auth.disconnect(request)
    response.delete_cookie(
        jira_auth.COOKIE_NAME,
        httponly=True,
        secure=jira_auth.COOKIE_SECURE,
        samesite="lax",
        path="/",
    )
    return {"connected": False, "message": "Jira disconnected"}


@app.post("/chat")
def chat(request: ChatRequest, http_request: Request):
    conversation_id = request.conversation_id or str(uuid4())
    try:
        result = run_smartdesk_graph(
            conversation_id=conversation_id,
            message=request.message,
            intent=request.intent,
            employee_email=str(request.employee_email) if request.employee_email else None,
            confirm_ticket=request.confirm_ticket,
            ticket_description_override=request.ticket_description_override,
            ticket_fields=request.ticket_fields,
            jira_session=jira_auth.get_session(http_request),
        )
        result["conversation_id"] = conversation_id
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
