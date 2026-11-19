# SmartDesk AI – LangGraph routing upgrade (Phase 1)

This upgrade adds graph-based routing while reusing the existing SmartDesk modules:
`backend.config`, `backend.data`, and `backend.rag`.

## What is implemented

- LangGraph `StateGraph` orchestration.
- Conditional routing to four branches:
  - `knowledge`
  - `create_ticket`
  - `ticket_status`
  - `other`
- Knowledge branch calls the existing `ask_knowledge_base()` RAG function.
- Unknown/insufficient RAG evidence returns an escalation offer.
- Create-ticket and ticket-status branches are placeholders only. They do not call Jira.

## Important temporary routing behavior

For this first phase, `intent` is supplied explicitly in the `/chat` request so you can test the graph branches independently.

In the next phase, add an LLM intent-classification node between `START` and the conditional router. That classifier will detect knowledge, create-ticket, ticket-status, and other intents automatically. Then implement the Jira write/read nodes and the HITL confirmation flow.

## Integrate into your existing project

Keep your existing `config.py`, `data.py`, `rag.py`, `jira_service.py`, and `tools.py`.

1. Copy `backend/agent_graph.py` into your existing `backend/` directory.
2. Replace your existing `backend/main.py` with the supplied `main.py`.
3. Add the packages from `requirements-langgraph.txt` to your existing requirements file.
4. Ensure your existing project package has `backend/__init__.py` (create an empty file if missing).
5. Keep your existing `.env`, dataset directory, and ChromaDB directory unchanged.

Expected layout:

```text
SmartDesk_AI/
├── backend/
│   ├── __init__.py
│   ├── main.py                 # replace with supplied main.py
│   ├── agent_graph.py          # new
│   ├── config.py               # existing
│   ├── data.py                 # existing
│   ├── rag.py                  # existing
│   ├── jira_service.py         # existing; not called in Phase 1
│   └── tools.py                # existing
├── dataset/
├── chroma_db/
├── .env
└── requirements.txt
```

## Install and run

From the project root:

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

## Test the graph routes

Knowledge route (this calls your existing RAG pipeline):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"How do I reset my password?","intent":"knowledge"}'
```

Create-ticket route (placeholder; no Jira ticket is created):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"My laptop is not starting","intent":"create_ticket","employee_email":"employee@example.com"}'
```

Ticket-status route (placeholder; no Jira lookup is performed):

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Show my open tickets","intent":"ticket_status","employee_email":"employee@example.com"}'
```

Other/clarification route:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Hello","intent":"other"}'
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

## Phase 2 implementation plan

1. Add `classify_intent` node using structured output from the configured LLM.
2. Route based on classifier output instead of request `intent`.
3. For knowledge: preserve current RAG behavior.
4. For create-ticket: collect email, summary and description; show preview; require explicit confirmation; only then call `jira_service.create_ticket()`.
5. For ticket-status: collect email; call `jira_service.get_employee_tickets()`; support multiple-ticket selection and comments.
6. Add LangGraph checkpointing keyed by `conversation_id` for multi-turn state. Do not rely on process-local dictionaries for persistent sessions.

## Notes

- The supplied `main.py` defaults to the knowledge route so existing basic `/chat` calls continue to exercise RAG.
- The `intent` field is deliberately temporary and must not be presented as automatic intent detection.
- No Jira create or read operation is triggered by this Phase 1 graph.
