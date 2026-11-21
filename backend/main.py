"""FastAPI entry point for the employee support agent."""
from contextlib import asynccontextmanager
from typing import Literal, Optional
from uuid import uuid4
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse
from backend import jira_auth
from pydantic import BaseModel, EmailStr, Field
from backend.graph import run_smartdesk_graph
from backend.config import logger
from backend.tracing import tracing_status
from backend.data import collection_count, load_all_files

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

app = FastAPI(title="SmartDesk AI Agent", version="1.3.0",
              description="Hybrid RAG with human-confirmed Jira issue creation.", lifespan=lifespan)

class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    message: str = Field(min_length=1)
    intent: Literal["knowledge", "create_ticket", "ticket_status", "other"] = "knowledge"
    employee_email: Optional[EmailStr] = None
    # None = normal query/preview; True = explicit confirm; False = explicit cancel.
    confirm_ticket: Optional[bool] = None
    ticket_description_override: Optional[str] = None
    ticket_fields: Optional[dict] = None

@app.get("/health")
def health():
    return {"status": "ok", "orchestration": "KnowledgeRAG+JiraHITL",
            "retrieval_strategy": "hybrid_bm25_dense_rrf", "knowledge_collection_count": collection_count(),
            "observability": {"provider": "LangSmith", **tracing_status()}}

@app.get("/graph")
def graph_definition():
    return {"format": "mermaid", "diagram": (
        "flowchart TD\n"
        " A[User Query] --> B[Chroma Dense + BM25 Retrieval] --> C{Evidence sufficient?}\n"
        " C -->|Yes| D[LLM Grounded Answer] --> E[Return Answer]\n"
        " C -->|No| F[LLM Ticket Draft] --> G[Collect Employee Email] --> H[Show Preview]\n"
        " H --> I{User Confirmation?}\n"
        " I -->|No| J[Cancel]\n I -->|Yes| K[Jira REST API] --> L[Return Issue Key + URL]"
    )}

@app.get("/api/jira/login")
def jira_login(request: Request):
    return jira_auth.start_login(request)

@app.get("/api/jira/callback")
def jira_callback(code: str, state: str):
    sid, site = jira_auth.finish_login(code, state)
    response = RedirectResponse(f"{jira_auth.FRONTEND_URL}?jira=connected")
    response.set_cookie(jira_auth.COOKIE_NAME, sid, httponly=True, secure=False, samesite="lax", max_age=86400*30)
    return response

@app.get("/api/jira/status")
def jira_status(request: Request):
    session = jira_auth.get_session(request)
    return {"connected": bool(session), "site_name": session.get("site_name") if session else None,
            "site_url": session.get("site_url") if session else None}

@app.post("/api/jira/logout")
def jira_logout(request: Request):
    jira_auth.disconnect(request)
    response = RedirectResponse(f"{jira_auth.FRONTEND_URL}?jira=disconnected", status_code=303)
    response.delete_cookie(jira_auth.COOKIE_NAME)
    return {"connected": False, "message": "Jira disconnected"}

@app.post("/chat")
def chat(request: ChatRequest, http_request: Request):
    conversation_id = request.conversation_id or str(uuid4())
    try:
        result = run_smartdesk_graph(
            conversation_id=conversation_id, message=request.message,
            intent=request.intent,
            employee_email=str(request.employee_email) if request.employee_email else None,
            confirm_ticket=request.confirm_ticket,
            ticket_description_override=request.ticket_description_override,
            ticket_fields=request.ticket_fields, jira_session=jira_auth.get_session(http_request),
        )
        result["conversation_id"] = conversation_id
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("SmartDesk chat request failed")
        raise HTTPException(status_code=500, detail="The support request could not be processed. Check backend logs.")
