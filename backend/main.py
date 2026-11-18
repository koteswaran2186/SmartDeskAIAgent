"""FastAPI entry point for the employee support agent."""
from contextlib import asynccontextmanager
from typing import Literal, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, EmailStr, Field

from backend.graph import run_smartdesk_graph
from backend.config import logger
from backend.data import collection_count, load_all_files


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        count = collection_count()
        if count == 0:
            logger.warning("Knowledge collection is empty; running first-time ingestion.")
            loaded = load_all_files()
            logger.info("Ingestion processed %d records.", loaded)
        else:
            logger.info("Using existing Chroma collection with %d records.", count)
    except Exception:
        logger.exception("Knowledge-base initialization failed.")
    yield

app = FastAPI(
    title="SmartDesk AI Agent",
    version="1.1.0",
    description="LangGraph conditional routing with existing SmartDesk RAG.",
    lifespan=lifespan,
)

class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    message: str = Field(min_length=1)
    # TEMPORARY: supplied explicitly to validate graph routing.
    # Replace with an LLM intent-classification node in Phase 2.
    intent: Literal["knowledge", "create_ticket", "ticket_status", "other"] = "knowledge"
    employee_email: Optional[EmailStr] = None
    # Set only in response to a pending ticket confirmation prompt.
    confirm_ticket: Optional[bool] = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "orchestration": "langgraph",
        "knowledge_collection_count": collection_count(),
    }


@app.get("/graph")
def graph_definition():
    """Return Mermaid representation for quick architecture inspection."""
    return {
        "format": "mermaid",
        "diagram": (
            "flowchart TD\n"
            "  A[START] --> B{Route by intent}\n"
            "  B -->|knowledge| C[Knowledge RAG node]\n"
            "  B -->|create_ticket| D[Create ticket placeholder]\n"
            "  B -->|ticket_status| E[Ticket status placeholder]\n"
            "  B -->|other| F[Clarification node]\n"
            "  C --> G[END]\n"
            "  D --> G\n"
            "  E --> G\n"
            "  F --> G"
        ),
    }


@app.post("/chat")
def chat(request: ChatRequest):
    conversation_id = request.conversation_id or str(uuid4())
    try:
        result = run_smartdesk_graph(
            conversation_id=conversation_id,
            message=request.message,
            intent=request.intent,
            employee_email=(
                str(request.employee_email) if request.employee_email else None
            ),
        )
        result["conversation_id"] = conversation_id
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("LangGraph chat request failed.")
        raise HTTPException(
            status_code=500,
            detail="The support request could not be processed. Check backend logs.",
        )
