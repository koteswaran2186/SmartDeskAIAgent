"""Robust JSON ingestion for the employee-support Chroma knowledge base.

The existing collection is reused. Documents are upserted with stable IDs, so
running this module again refreshes records without deleting the collection.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from backend.config import embeddings, logger

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATASET_DIR = Path(os.getenv("DATASET_DIR", PROJECT_DIR / "dataset")).expanduser()
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / "chroma_db")).expanduser()
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "enterprise_knowledge_base")


vector_db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(CHROMA_DIR),
)


def _safe_text(value: Any) -> str:
    """ Internal helper that supports the safe text operation. """
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def _resolve_dataset_files() -> list[Path]:
    """Return every JSON file directly inside the project-level dataset folder."""
    if not DATASET_DIR.exists():
        logger.warning("Dataset directory does not exist: %s", DATASET_DIR)
        return []

    resolved = sorted(
        (path for path in DATASET_DIR.glob("*.json") if path.is_file()),
        key=lambda path: path.name.lower(),
    )

    if not resolved:
        logger.warning("No JSON files found in dataset directory: %s", DATASET_DIR)
    else:
        logger.info("Found %d JSON dataset file(s) in %s", len(resolved), DATASET_DIR)
        for file_path in resolved:
            logger.info("Dataset discovered: %s", file_path.name)

    return resolved


def load_json(file_path: Path) -> Any:
    """Load JSON and safely repair invalid backslash escapes and trailing commas."""

    raw = file_path.read_text(encoding="utf-8-sig")

    # First, try standard JSON parsing without modifications.
    try:
        return json.loads(raw)

    except json.JSONDecodeError as original_error:
        logger.warning(
            "Initial JSON parsing failed for %s: %s",
            file_path.name,
            original_error,
        )

    # Remove trailing commas before closing braces or brackets.
    cleaned = re.sub(r",\s*([}\]])", r"\1", raw)

    # Escape backslashes that are not valid JSON escape sequences.
    # Valid escapes: ", \, /, b, f, n, r, t and valid \uXXXX.
    cleaned = re.sub(
        r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})',
        r"\\\\",
        cleaned,
    )

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError as error:
        logger.error(
            "Unable to parse JSON file: %s | Line: %d | Column: %d | Error: %s",
            file_path.name,
            error.lineno,
            error.colno,
            error.msg,
        )

        raise ValueError(
            f"Invalid JSON in {file_path.name} "
            f"at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error


def source_group_for_source(source_name: str) -> str:
    """Map a dataset filename to its precise knowledge-base source group."""
    name = re.sub(r"[^a-z0-9]+", "_", str(source_name or "").lower()).strip("_")
    if "it" in name or "support" in name:
        return "it_support"
    if "onboard" in name:
        return "onboarding"
    if "payroll" in name or "comp" in name or "salary" in name:
        return "payroll_compensation"
    if "hr" in name or "policy" in name:
        return "hr_policy"
    return "general"


def domain_for_source(source_name: str) -> str:
    """Map a dataset filename to its broad specialist domain."""
    return "it" if source_group_for_source(source_name) == "it_support" else "hr"


def _record_document(
    *,
    source_name: str,
    record_id: Any,
    question: Any,
    answer: Any,
    category: Any = "General",
    record_type: str = "question_answer",
    extra: dict[str, Any] | None = None,
) -> Document | None:
    """ Internal helper that supports the record document operation. """
    question, answer = _safe_text(question), _safe_text(answer)
    if not question and not answer:
        return None

    category_text = _safe_text(category) or "General"
    page_content = (
        f"Source: {source_name}\nCategory: {category_text}\nQuestion: {question}\nAnswer: {answer}"
    )
    metadata: dict[str, Any] = {
        "source": source_name,
        "record_id": _safe_text(record_id) or "unknown",
        "category": category_text,
        "record_type": record_type,
        "domain": domain_for_source(source_name),
        "source_group": source_group_for_source(source_name),
        "source_label": {
            "it_support": "IT Support Knowledge Base",
            "hr_policy": "HR Policies",
            "onboarding": "Onboarding Guide",
            "payroll_compensation": "Payroll & Compensation Policy",
        }.get(source_group_for_source(source_name), "Employee Knowledge Base"),
    }
    for key, value in (extra or {}).items():
        if value is not None:
            metadata[key] = _safe_text(value)
    return Document(page_content=page_content, metadata=metadata)


def create_documents(data: Any, source_name: str) -> tuple[list[Document], list[str]]:
    """ Convert loaded source records into normalized LangChain documents with source metadata. """
    documents: list[Document] = []
    ids: list[str] = []

    def add(doc: Document | None, record_id: Any) -> None:
        """ Implement the add operation used by this module. """
        if doc is None:
            return
        stable_id = f"{source_name}:{_safe_text(record_id) or len(ids)}"
        documents.append(doc)
        ids.append(stable_id)

    if isinstance(data, list):
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                continue

            # HR policy Q&A records (capitalized keys).
            question = item.get("Question", item.get("question", ""))
            answer = item.get("Answer", item.get("answer", ""))

            # IT support history records are examples, not policy statements.
            if not question and not answer and ("subject" in item or "description" in item):
                question = item.get("subject", "")
                answer = item.get("description", "")
                record_type = "it_support_ticket"
                extra = {
                    "priority": item.get("priority"),
                    "requester_email": item.get("requesterEmail"),
                    "created_at": item.get("createdAt"),
                }
            else:
                record_type = "question_answer"
                extra = {}

            record_id = (
                item.get("ID")
                or item.get("id")
                or item.get("ticketId")
                or item.get("ticket_id")
                or f"record_{index}"
            )
            doc = _record_document(
                source_name=source_name,
                record_id=record_id,
                question=question,
                answer=answer,
                category=item.get("Category", item.get("category", "General")),
                record_type=record_type,
                extra=extra,
            )
            add(doc, record_id)

    elif isinstance(data, dict):
        categories = data.get("categories", [])
        if not isinstance(categories, list):
            raise ValueError(f"'categories' must be a list in {source_name}")

        for cat_index, category_data in enumerate(categories):
            if not isinstance(category_data, dict):
                continue
            category_name = category_data.get("category", "General")
            for item_index, item in enumerate(category_data.get("items", [])):
                if not isinstance(item, dict):
                    continue
                record_id = item.get("id") or item.get("ID") or f"{cat_index}_{item_index}"
                doc = _record_document(
                    source_name=source_name,
                    record_id=record_id,
                    question=item.get("question", item.get("Question", "")) or "",
                    answer=item.get("answer", item.get("Answer", "")) or "",
                    category=category_name,
                )
                add(doc, record_id)
    else:
        raise ValueError(f"Unsupported JSON structure in {source_name}: {type(data).__name__}")

    return documents, ids


def load_all_files(batch_size: int = 100) -> int:
    """Upsert all available dataset records into the existing collection."""
    total = 0
    per_source: dict[str, int] = {}

    for file_path in _resolve_dataset_files():
        logger.info("Reading dataset: %s", file_path.name)
        data = load_json(file_path)
        docs, ids = create_documents(data, file_path.stem)

        for start in range(0, len(docs), batch_size):
            stop = start + batch_size
            # LangChain Chroma uses stable IDs to upsert existing records.
            vector_db.add_documents(documents=docs[start:stop], ids=ids[start:stop])

        per_source[file_path.name] = len(docs)
        total += len(docs)
        logger.info("Upserted %d records from %s", len(docs), file_path.name)

    logger.info(
        "Ingestion complete: processed=%d, collection_count=%d, by_source=%s",
        total,
        vector_db._collection.count(),
        per_source,
    )
    return total


def clear_all_records() -> int:
    """Delete all records from the Chroma collection without dropping it."""
    existing_ids = vector_db._collection.get(include=[])["ids"]
    if existing_ids:
        vector_db.delete(ids=existing_ids)
    logger.info("Cleared %d records. Current count: %d", len(existing_ids), collection_count())
    return len(existing_ids)


def rebuild_knowledge_base(batch_size: int = 100) -> int:
    """Rebuild the KB from source JSON files, removing stale/legacy Chroma rows."""
    removed = clear_all_records()
    loaded = load_all_files(batch_size=batch_size)
    logger.info(
        "Knowledge base rebuilt: removed=%d, loaded=%d, final_count=%d",
        removed, loaded, collection_count(),
    )
    return loaded


def collection_count() -> int:
    """ Return the number of records currently stored in the knowledge collection. """
    return int(vector_db._collection.count())


if __name__ == "__main__":
    # A clean rebuild prevents stale records with legacy/missing source metadata
    # from continuing to appear in retrieval results.
    loaded = rebuild_knowledge_base()
    print(f"Knowledge base rebuilt. Loaded {loaded} source records.")
    print(f"Total records currently in ChromaDB: {collection_count()}")
