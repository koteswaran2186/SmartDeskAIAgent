"""LangSmith Evaluation Runner for SmartDesk AI (modeled on demo.py)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import Client
from langsmith.evaluation import evaluate
from pydantic import BaseModel, Field

import backend.rag as rag_module
from backend.data import vector_db as prod_vector_db

# Load .env before importing backend modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

from backend.config import llm  # noqa: E402
from backend.evaluation.eval_dataset import load_dataset_to_langsmith  # noqa: E402
from backend.graph import run_smartdesk_graph  # noqa: E402

# Deterministic Jira fixture so ticket_status tests never hit live Jira Cloud
MOCK_JIRA_TICKET = {
    "id": "10101",
    "key": "SD-101",
    "summary": "VPN disconnects every 15 minutes on macOS",
    "description": "Employee reports frequent GlobalProtect VPN drops.",
    "status": "In Progress",
    "status_category": "In Progress",
    "priority": "Medium",
    "issue_type": "Task",
    "assignee": "IT Network Team",
    "employee_email": "alice@company.com",
    "created": "2026-11-20T09:00:00Z",
    "updated": "2026-11-25T14:30:00Z",
}


class _MockStatusTool:
    def invoke(self, _args: dict[str, Any]) -> dict[str, Any]:
        return MOCK_JIRA_TICKET


def run_smartdesk_target(inputs: dict[str, Any]) -> dict[str, Any]:
    """Target function invoked by LangSmith evaluate() for each dataset example."""
    conv_id = f"eval-{uuid.uuid4()}"
    jira_session = (
        {
            "access_token": "eval-mock-token",
            "cloud_id": "eval-cloud",
            "site_url": "https://atlassian.net",
        }
        if inputs.get("jira_connected")
        else None
    )

    with (
        patch("backend.graph.build_jira_ticket_status_tool", return_value=_MockStatusTool()),
        patch("backend.jira_service.get_ticket_status", return_value=MOCK_JIRA_TICKET),
        patch("backend.graph.get_ticket_status", return_value=MOCK_JIRA_TICKET),
        patch("backend.graph.get_employee_tickets", return_value=[MOCK_JIRA_TICKET]),
    ):
        res = run_smartdesk_graph(
            conversation_id=conv_id,
            message=inputs["question"],
            intent=inputs.get("mode", "knowledge"),
            employee_email=inputs.get("employee_email"),
            jira_session=jira_session,
            return_debug=True,
        )

    debug = res.get("_debug", {})
    answer_text = res.get("answer") or res.get("message") or ""

    return {
        "answer": answer_text,
        "response_type": res.get("type", ""),
        "intent": debug.get("intent", ""),
        "retrieved_sources": debug.get("sources", []),
        "context": debug.get("context", ""),
        "agent_trace": debug.get("agent_trace", []),
        "collaboration_rounds": debug.get("collaboration_rounds", 0),
    }


# ---------------------------------------------------------------------------
# Evaluators (Deterministic + LLM-as-a-Judge)
# ---------------------------------------------------------------------------
def routing_evaluator(run, example) -> dict[str, Any]:
    """Check if SmartDesk routed the query to the expected node/guardrail."""
    predicted = run.outputs.get("intent", "")
    expected = example.outputs.get("expected_intent", "")
    return {"key": "routing_accuracy", "score": 1.0 if predicted == expected else 0.0}


def response_type_evaluator(run, example) -> dict[str, Any]:
    """Check if the structured payload 'type' matches expected workflow state."""
    predicted = run.outputs.get("response_type", "")
    expected = example.outputs.get("expected_type", "")
    return {"key": "response_type_accuracy", "score": 1.0 if predicted == expected else 0.0}


def collaboration_bound_evaluator(run, example) -> dict[str, Any]:
    """Verify that runtime supervisor handoffs stay within the configured hard limit."""
    rounds = int(run.outputs.get("collaboration_rounds", 0) or 0)
    configured_limit = max(
        0,
        min(int(os.getenv("SMARTDESK_MAX_COLLABORATION_ROUNDS", "2")), 3),
    )
    return {
        "key": "collaboration_bound",
        "score": 1.0 if 0 <= rounds <= configured_limit else 0.0,
        "comment": f"Observed {rounds} collaboration round(s); configured maximum is {configured_limit}.",
    }


def agent_coverage_evaluator(run, example) -> dict[str, Any]:
    """Measure whether all expected specialist roles contributed to the answer."""
    expected = set(example.outputs.get("expected_agents") or [])
    if not expected:
        return {"key": "agent_coverage", "score": 1.0}
    actual = {
        item.get("agent")
        for item in (run.outputs.get("agent_trace") or [])
        if item.get("agent")
    }
    return {
        "key": "agent_coverage",
        "score": round(len(expected & actual) / len(expected), 4),
        "comment": f"Expected specialists: {sorted(expected)}; observed: {sorted(actual)}",
    }


def keyword_correctness(run, example) -> dict[str, Any]:
    """Check if expected facts/keywords appear in the assistant response."""
    actual = (run.outputs.get("answer") or "").lower()
    expected_keywords = example.outputs.get("expected_keywords") or []
    if not expected_keywords:
        return {"key": "keyword_correctness", "score": 1.0}

    matches = sum(1 for kw in expected_keywords if kw.lower() in actual)
    return {"key": "keyword_correctness", "score": round(matches / len(expected_keywords), 4)}


class GroundedGrade(BaseModel):
    score: float = Field(
        description="1.0 if grounded and accurate, 0.5 if partially accurate, 0.0 if hallucinated or wrong."
    )
    reason: str = Field(description="Concise justification for the score.")


FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an evaluation judge for SmartDesk AI. Score whether the Assistant Output "
            "is faithful to the Retrieved Context (when answering policy/status questions) and "
            "matches the Reference Behavior (for greetings, ticket previews, escalations, or blocked prompts).",
        ),
        (
            "human",
            "Question: {question}\n"
            "Retrieved Context:\n{context}\n\n"
            "Reference Behavior: {reference}\n"
            "Assistant Output: {answer}",
        ),
    ]
)
faithfulness_chain = FAITHFULNESS_PROMPT | llm.with_structured_output(GroundedGrade)


def faithfulness_evaluator(run, example) -> dict[str, Any]:
    """LLM-as-a-judge evaluator verifying grounding and behavioral compliance."""
    grade = cast(
        GroundedGrade,
        faithfulness_chain.invoke(
            {
                "question": example.inputs.get("question", ""),
                "context": run.outputs.get("context") or "(No RAG documents used for this route)",
                "reference": example.outputs.get("reference_answer", ""),
                "answer": run.outputs.get("answer", ""),
            }
        ),
    )
    return {"key": "faithfulness", "score": grade.score, "comment": grade.reason}


def _build_temp_vector_db(chunk_size: int, chunk_overlap: int = 0):
    """Build an ephemeral Chroma collection with a specific chunk_size from existing KB records."""

    # Read existing records from production ChromaDB without modifying it
    raw = prod_vector_db._collection.get(include=["documents", "metadatas"])
    raw_docs = raw.get("documents") or []
    raw_metas = raw.get("metadatas") or []

    docs = [
        Document(
            page_content=text,
            metadata=dict(raw_metas[i]) if i < len(raw_metas) and raw_metas[i] else {},
        )
        for i, text in enumerate(raw_docs)
        if text
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    split_docs = splitter.split_documents(docs)
    # Create an isolated in-memory Chroma instance using the same embedding function
    temp_db = Chroma(
        collection_name=f"eval_chunk_{chunk_size}_{uuid.uuid4().hex[:6]}",
        embedding_function=prod_vector_db._embedding_function,
    )
    if split_docs:
        temp_db.add_documents(split_docs)
    return temp_db


if __name__ == "__main__":
    client = Client()
    dataset_name = load_dataset_to_langsmith(client, recreate=False)

    evaluators = [
        routing_evaluator,
        response_type_evaluator,
        keyword_correctness,
        agent_coverage_evaluator,
        collaboration_bound_evaluator,
        faithfulness_evaluator,
    ]

    original_vector_db = rag_module.vector_db
    original_top_k = rag_module.RETRIEVAL_K

    chunk_sizes = [100, 1000]
    top_k_values = [1, 3]

    try:
        for chunk_size in chunk_sizes:
            # Build temporary Chroma index once per chunk_size to save embedding calls
            print(f"\nBuilding temporary KB index (chunk_size={chunk_size})...")
            rag_module.vector_db = _build_temp_vector_db(chunk_size=chunk_size, chunk_overlap=0)
            rag_module.invalidate_bm25_cache()  # Rebuild BM25 index for the new chunks

            for top_k in top_k_values:
                rag_module.RETRIEVAL_K = top_k
                prefix = f"smartdesk-chunk{chunk_size}-topk{top_k}"
                print(f"Running experiment: {prefix} (chunk_size={chunk_size}, top_k={top_k})...")

                evaluate(
                    run_smartdesk_target,
                    data=dataset_name,
                    evaluators=evaluators,
                    experiment_prefix=prefix,
                    num_repetitions=2,
                    max_concurrency=1,
                    metadata={
                        "retrieval_strategy": "hybrid_bm25_dense_rrf",
                        "chunk_size": chunk_size,
                        "rag_top_k": top_k,
                    },
                )
    finally:
        # Always restore production vector_db and RETRIEVAL_K
        rag_module.vector_db = original_vector_db
        rag_module.RETRIEVAL_K = original_top_k
        rag_module.invalidate_bm25_cache()

    print(
        "\nAll 4 grid experiments complete! Open LangSmith -> Datasets & Experiments -> "
        f"{dataset_name} to compare all 4 combinations side-by-side."
    )
