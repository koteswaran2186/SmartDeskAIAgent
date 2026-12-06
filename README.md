# SmartDesk AI — Intelligent IT & HR Operations Agent

SmartDesk AI is a full-stack conversational IT and HR help desk built with **FastAPI**, **React**, **LangGraph**, **ChromaDB**, **BM25 hybrid retrieval**, **Redis**, **OpenAI**, and **Jira Cloud**. Employees can ask questions against a curated knowledge base, receive grounded answers with source references, escalate unsupported issues through a Human-in-the-Loop (HITL) Jira workflow, and search for ticket status and support-team updates.

The application also includes employee username/password authentication, Redis-backed session management, Atlassian OAuth 2.0 (3LO), duplicate-ticket checks, input guardrails, retry handling, and optional LangSmith tracing/evaluation.

> **Implementation note:** This README describes the code in the current `SmartDesk_AI_P0_Fixes.zip` project snapshot. The supplied archive contains one `backend/main.py` and one starter dataset file (`dataset/smartdesk_it_hr_knowledge.json`). It does not currently contain a `requirements.txt` or `.env.example`; the Python install command below therefore lists the runtime packages directly. Pin and maintain these dependencies in a requirements file before a reproducible deployment.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Knowledge Base and Semantic Chunking](#knowledge-base-and-semantic-chunking)
- [Ticket Workflow and Jira Integration](#ticket-workflow-and-jira-integration)
- [Authentication and Session Management](#authentication-and-session-management)
- [Project Structure](#project-structure)
- [Environment Configuration](#environment-configuration)
- [Setup and Run](#setup-and-run)
- [API Endpoints](#api-endpoints)
- [Example User Journeys](#example-user-journeys)
- [Evaluation and Observability](#evaluation-and-observability)
- [Security and Operational Notes](#security-and-operational-notes)
- [Troubleshooting](#troubleshooting)

---

## Key Capabilities

### 1. Knowledge-grounded employee support

- Dense semantic retrieval from ChromaDB using OpenAI `text-embedding-3-small` embeddings.
- Sparse lexical retrieval using a BM25 implementation over the same ChromaDB records.
- Reciprocal Rank Fusion (RRF) combines dense and BM25 rankings.
- The LLM generates the final answer **after retrieval**, using retrieved evidence and a grounding instruction.
- The answer-generation step returns a sufficiency decision. When the evidence is inadequate, SmartDesk avoids inventing a policy answer and offers escalation instead.
- Retrieved source metadata is returned with the answer for traceability.

### 2. Conversational routing with LangGraph

The graph supports knowledge questions, explicit ticket creation, ticket-status requests, greetings/general chat, and clarification or out-of-scope handling. Natural-language intent classification is used to route employee messages. A selected UI mode alone does not silently create a Jira issue; ticket creation requires an explicit request and a later confirmation.

### 3. Human-confirmed Jira ticket creation

- Drafts a Jira issue with summary, description, category, employee ID, employee email, priority, and labels.
- Shows an editable ticket preview before any Jira write operation.
- Creates the issue only after the employee explicitly confirms.
- Supports cancellation of the pending preview.
- Checks for likely duplicate Jira issues before creating a new one.
- Returns the created issue key and Jira link when creation succeeds.
- Maps the UI priority **Critical** to Jira's standard **Highest** priority name; the other supported Jira priority names are `Lowest`, `Low`, `Medium`, `High`, and `Highest`.
- Sends the employee email to Jira custom field `customfield_10044` by default (configurable through `JIRA_EMAIL_FIELD`).

### 4. Jira ticket search and status

Employees can search by issue key, employee email, or issue description/query. The integration can return matching tickets, allow selection of a ticket, and show ticket details such as status, priority, assignee, dates, description, and support-team comments. The employee-email lookup uses the configured Jira employee-email custom field. If no matching tickets are found, the UI displays an explicit empty result.

### 5. Redis-backed state and employee identity

- Employee login sessions are stored in Redis; the browser receives an HTTP-only session cookie.
- Conversation history and pending/completed HITL ticket state are stored in Redis with configurable expiry.
- Conversation IDs are namespaced by authenticated employee username to prevent one employee from continuing another employee's conversation.
- Employee ID and email are taken from the authenticated employee record on the backend. Browser-submitted identity fields are not treated as authoritative.
- Login attempts are rate-limited using Redis counters.

---

## Architecture

```mermaid
flowchart TD
    Employee([Employee]) --> Browser[React UI<br/>frontend/src/App.jsx<br/>localhost:5173]
    Browser -->|/api requests| Vite[Vite Dev Server]
    Vite -->|proxy| Express[Node / Express Gateway<br/>frontend/server.js<br/>localhost:3000]
    Express -->|REST| API[FastAPI<br/>backend/main.py<br/>localhost:8000]

    API --> Auth[Employee Authentication<br/>backend/employee_auth.py]
    Auth --> Redis[(Redis<br/>employee sessions)]
    API --> Guard[Input Guardrails<br/>backend/guardrails.py]
    API --> Session[Conversation / HITL State<br/>backend/session_store.py]
    Session --> Redis
    Session --> Context[Context Manager<br/>backend/context/manager.py]
    Context --> Graph[LangGraph Supervisor + Specialists<br/>backend/graph.py]

    Graph --> Intent{Intent / Workflow}
    Intent -->|Greeting| General[General Chat LLM]
    Intent -->|Knowledge| Rewrite[Contextual Query Handling]
    Rewrite --> Retrieval[Hybrid Retrieval + RRF<br/>backend/rag.py]

    subgraph Knowledge_Base[Knowledge Base]
        Retrieval --> Dense[(ChromaDB<br/>text-embedding-3-small)]
        Retrieval --> Sparse[BM25 Lexical Search]
        Ingest[JSON Ingestion<br/>backend/data.py] --> Dense
    end

    Retrieval --> Ground[Grounded Answer Generation<br/>sufficient_context]
    Ground -->|Sufficient evidence| Answer([Answer + Sources])
    Ground -->|Insufficient evidence| Offer[Offer Jira Escalation]

    Intent -->|Explicit create request| Draft[Ticket Draft Generator]
    Offer --> Draft
    Draft --> Preview[Editable Ticket Preview]
    Preview --> Confirm{Employee confirms?}
    Confirm -->|Cancel| Cancel[Discard Pending Draft]
    Confirm -->|Confirm| Duplicate[Duplicate Ticket Check]
    Duplicate -->|No duplicate| JiraWrite[Jira Cloud REST API v3<br/>Create Issue]
    Duplicate -->|Existing issue| Existing[Return Existing Issue]
    JiraWrite --> Answer
    Existing --> Answer

    Intent -->|Ticket status / search| JiraRead[Jira Search, Details & Comments]
    JiraRead --> Answer

    API --> OAuth[Atlassian OAuth 2.0 3LO<br/>backend/jira_auth.py]
    OAuth --> Redis
    OAuth <--> JiraCloud[Jira Cloud]
```

### Main request flow

1. The employee signs in through the React application.
2. FastAPI validates the employee credentials and creates a Redis-backed session.
3. The `/chat` endpoint validates the employee session and forwards the message, authenticated identity, conversation state, and Jira session to the LangGraph workflow.
4. For a knowledge request, SmartDesk retrieves relevant ChromaDB and BM25 records, fuses the rankings with RRF, and asks the LLM to answer only from the retrieved evidence.
5. For an unsupported issue, SmartDesk offers ticket creation and prepares an editable preview. Jira is not modified until the employee confirms.
6. For a status/search request, SmartDesk uses the connected Jira session to retrieve matching issues and details.

---

## Knowledge Base and Semantic Chunking

### Dataset coverage

The current project contains four knowledge-base JSON files:

| Dataset | Records |
|---|---:|
| `dataset/ITSupportDataset.json` | 91 |
| `dataset/hr-policies.json` | 64 |
| `dataset/onboarding.json` | 25 |
| `dataset/payroll_Comp.json` | 20 |
| **Total** | **200** |

Two files contain trailing commas; `backend/data.py` includes the repair logic used by ingestion. Dataset presence and parseability are source-archive checks; successful ingestion and retrieval must be confirmed against the running ChromaDB instance.

### Record-level semantic chunking (`backend/data.py`)

SmartDesk uses record-level semantic Q&A ingestion rather than arbitrary fixed-size splitting for the live knowledge base:

- **Atomic semantic units:** each Q&A/support record is converted into one LangChain `Document`.
- **Contextual enrichment:** the document text includes source, category, question, and answer information, with metadata such as source, record ID, category, and record type.
- **Stable IDs:** records use deterministic IDs based on source filename and record ID, allowing ChromaDB upserts to refresh existing records rather than creating a new vector on every ingestion run.
- **Record types:** policy/Q&A records are distinguished from historical IT-support-ticket examples so that historical tickets are not presented as authoritative company policy.

### Why this strategy?

- Keeps a question and its answer together as a complete semantic unit.
- Gives dense embeddings useful context about the source and category.
- Improves lexical matching because the question, answer, and category terms are all indexed for BM25.
- Supports safe repeat ingestion through stable record IDs.

### Retrieval flow (`backend/rag.py`)

1. Dense retrieval searches the ChromaDB collection.
2. BM25 scores the lexical relevance of records from the same collection.
3. Reciprocal Rank Fusion combines the two ranked result sets without comparing their different raw score scales.
4. The grounded-answer chain evaluates whether the retrieved context is sufficient and generates the response from that context.
5. If the evidence is insufficient, the result is marked for escalation rather than fabricating an answer.

ChromaDB is the source of truth for indexed records. The BM25 index is cached in process and rebuilt when the collection count changes.

---

## Ticket Workflow and Jira Integration

### Create-ticket lifecycle

```mermaid
flowchart TD
    A[Employee describes issue] --> B{Knowledge evidence sufficient?}
    B -->|Yes| C[Return grounded answer]
    B -->|No / explicit ticket request| D[Generate ticket draft]
    D --> E[Show editable preview]
    E --> F{Employee decision}
    F -->|Cancel| G[Clear pending draft]
    F -->|Confirm| H[Validate required fields]
    H --> I[Check likely duplicates]
    I -->|Duplicate found| J[Return existing Jira issue]
    I -->|No duplicate| K[Create Jira issue]
    K --> L[Return issue key and URL]
```

The preview contains the ticket summary, description, employee ID, employee email, priority, and labels. The backend obtains the employee ID and email from the authenticated employee session and does not trust identity values sent by the browser. The user may edit the ticket content in the preview before confirming.

### Jira configuration

- Jira Cloud OAuth uses Atlassian OAuth 2.0 (3LO).
- The required OAuth scopes default to `read:jira-user read:jira-work write:jira-work offline_access` and can be overridden with `ATLASSIAN_SCOPES`.
- Jira issue creation uses the Jira Cloud REST API v3.
- Set `JIRA_PROJECT_KEY` to the target project key.
- Configure `JIRA_ISSUE_TYPE_NAME` (default: `Task`) or `JIRA_ISSUE_TYPE_ID` to match an issue type available in the target project.
- Employee email is written to Jira custom field `customfield_10044` by default. If your Jira instance uses a different field, set `JIRA_EMAIL_FIELD` to its custom field ID.

**Important:** The Jira custom field must exist in the target project and be available on the create-issue screen/context. The employee-email JQL lookup also depends on that field being searchable in your Jira configuration.

---

## Context Management Layer

The application includes a short-term context layer under `backend/context/` that works alongside (not instead of) the existing Redis session store and employee long-term memory:

- `backend/context/manager.py` manages the conversation summary, recent turns, active task, intent, task status, and safe collected-information metadata.
- `backend/context/summarizer.py` performs bounded extractive summarization. It does not invent facts or require an additional model call.
- `backend/graph.py` appends each user/assistant turn to the context record in the same Redis update used by the existing conversation store, then passes the summary and active task to the supervisor and specialist agents.
- The existing `backend/long_term_memory.py` remains responsible for employee-scoped cross-conversation memory. ChromaDB remains the company knowledge base. Jira remains the source of truth for ticket records.
- Context records are nested in the existing employee-namespaced conversation Redis record, so the current TTL and isolation rules continue to apply. Jira pending/completed ticket fields are preserved when context is cleared.

Optional context settings (defaults shown):

```dotenv
SMARTDESK_CONTEXT_MAX_RECENT_TURNS=12
SMARTDESK_CONTEXT_SUMMARY_MAX_CHARS=3500
```

The short-term context layer is conversation-scoped. Employee identity is still obtained from the authenticated backend session; never accept it from the browser or an LLM-generated context field. Do not store passwords, OAuth tokens, or secrets in context. The current summarizer is extractive and bounded; replace it with an LLM summarizer only after adding explicit factuality, privacy, and regression tests.

Run the focused tests with:

```bash
pytest -q tests/test_context_management.py
```

## Authentication and Session Management

### Employee sign-in

Employee accounts are configured through `SMARTDESK_EMPLOYEE_USERS_JSON` in the project-root `.env` file. Each account requires a username, email, employee ID, display name, and PBKDF2-SHA256 password hash. Raw employee passwords are not stored in Redis or in the account JSON.

Generate a password hash interactively from the project root:

```bash
python -m backend.employee_auth --hash
```

Use the generated hash in the `password_hash` field of the employee JSON configuration. Passwords must be at least 10 characters long when generating the hash.

### Redis-backed sessions

Redis stores:

- Employee authentication sessions and login-failure counters.
- Multi-turn conversation memory.
- Pending and completed ticket-confirmation state.
- Jira OAuth state and encrypted Jira authorization sessions.

Employee and Jira session cookies are HTTP-only. Employee session lifetime, Jira session lifetime, Redis prefixes, and pending/completed HITL lifetimes can be configured through environment variables.

### Jira OAuth token encryption

Jira access/refresh-token data is encrypted before being stored in Redis. A stable Fernet key is required. Generate one with:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Set the generated value as `JIRA_TOKEN_ENCRYPTION_KEY`. Keep this key stable and backed up securely. If it is changed or lost, previously stored encrypted Jira sessions cannot be decrypted; employees will need to disconnect and reconnect Jira.

---

## Project Structure

```text
SmartDesk-AI/
├── backend/
│   ├── context/
│   │   ├── __init__.py
│   │   ├── manager.py          # Redis-backed conversation/task context
│   │   └── summarizer.py       # Bounded extractive conversation summary
│   ├── evaluation/
│   │   ├── eval_dataset.py
│   │   └── eval_runner.py
│   ├── main.py                 # FastAPI, authentication, Jira OAuth and chat APIs
│   ├── graph.py                # LangGraph supervisor, specialists and synthesis
│   ├── rag.py                  # Chroma dense + BM25 retrieval and grounded generation
│   ├── data.py                 # JSON ingestion and ChromaDB upserts
│   ├── jira_service.py         # Jira creation, search, status and ticket details
│   ├── jira_auth.py            # Atlassian OAuth and Redis-backed encrypted sessions
│   ├── employee_auth.py        # Employee authentication and Redis sessions
│   ├── session_store.py        # Redis conversation, OAuth and HITL state
│   ├── long_term_memory.py     # Employee-scoped cross-conversation memory
│   ├── guardrails.py
│   ├── prompts.py
│   ├── tools.py
│   ├── retry.py
│   ├── tracing.py
│   └── config.py
├── dataset/
│   ├── ITSupportDataset.json
│   ├── hr-policies.json
│   ├── onboarding.json
│   └── payroll_Comp.json
├── frontend/
│   ├── server.js
│   ├── package.json
│   └── src/
├── tests/
│   ├── test_context_management.py
│   └── ...
├── docker-compose.yaml
├── requirements.txt
├── pyproject.toml
├── .env.context.example
└── README.md
```

`backend/chroma_db/` is created/populated when the knowledge collection is initialized. Keep the project-root `.env` out of source control.

## Environment Configuration

Create a `.env` file in the **project root** (the same directory as `backend/`, `frontend/`, and `dataset/`). Do not put it only inside `backend/` or `frontend/`.

Example configuration:

```env
# OpenAI (required)
OPENAI_API_KEY=your-openai-api-key

# Jira Cloud OAuth 2.0 (required for Jira workflows)
ATLASSIAN_CLIENT_ID=your-atlassian-oauth-client-id
ATLASSIAN_CLIENT_SECRET=your-atlassian-oauth-client-secret
ATLASSIAN_REDIRECT_URI=http://localhost:8000/api/jira/callback
FRONTEND_URL=http://localhost:5173
ATLASSIAN_SCOPES=read:jira-user read:jira-work write:jira-work offline_access

# Jira project and issue settings
JIRA_PROJECT_KEY=SD
JIRA_ISSUE_TYPE_NAME=Task
# Optional alternative to JIRA_ISSUE_TYPE_NAME:
# JIRA_ISSUE_TYPE_ID=10001
# Jira employee email custom field (defaults to customfield_10044)
JIRA_EMAIL_FIELD=customfield_10044
JIRA_TOKEN_ENCRYPTION_KEY=replace-with-a-generated-fernet-key

# Redis (required for employee sessions, conversation memory and Jira auth)
REDIS_URL=redis://localhost:6379/0
REDIS_KEY_PREFIX=smartdesk:session:
REDIS_CONNECT_TIMEOUT=3
REDIS_SOCKET_TIMEOUT=3

# Employee accounts (required for employee login)
# Replace the placeholder password hash with the value generated by:
# python -m backend.employee_auth --hash
SMARTDESK_EMPLOYEE_USERS_JSON=[{"username":"employee1","email":"employee1@example.com","employee_id":"EMP001","display_name":"Employee One","password_hash":"pbkdf2_sha256$REPLACE$WITH$GENERATED_HASH"}]

# Employee session and cookie settings
SMARTDESK_EMPLOYEE_COOKIE_NAME=smartdesk_employee_session
SMARTDESK_EMPLOYEE_SESSION_TTL_SECONDS=28800
SMARTDESK_COOKIE_SECURE=false
SMARTDESK_LOGIN_FAILURE_LIMIT=8
SMARTDESK_LOGIN_FAILURE_WINDOW_SECONDS=900

# Conversation and HITL state expiry
SMARTDESK_SESSION_TTL_SECONDS=86400
SMARTDESK_HITL_PENDING_TTL_SECONDS=1800
SMARTDESK_HITL_COMPLETED_TTL_SECONDS=3600

# ChromaDB and dataset paths
CHROMA_DIR=backend/chroma_db
CHROMA_COLLECTION_NAME=enterprise_knowledge_base
DATASET_DIR=dataset

# Hybrid retrieval tuning (optional)
RAG_TOP_K=5
RAG_BM25_K1=1.5
RAG_BM25_B=0.75
RAG_RRF_CONSTANT=60

# Jira OAuth session settings (optional)
JIRA_OAUTH_STATE_TTL_SECONDS=600
JIRA_AUTH_SESSION_TTL_SECONDS=2592000
COOKIE_SECURE=false

# Observability (optional; disabled by default)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=SmartDeskAI
APP_ENV=development
```

### Environment variable notes

- `OPENAI_API_KEY` is required when importing the backend configuration.
- `REDIS_URL` must point to a running Redis server. Redis is required for employee login and the current conversation/Jira session implementation.
- `ATLASSIAN_CLIENT_ID` and `ATLASSIAN_CLIENT_SECRET` are required to initiate Jira OAuth. Configure the callback URL in the Atlassian developer console to exactly match `ATLASSIAN_REDIRECT_URI`.
- `JIRA_TOKEN_ENCRYPTION_KEY` must be a valid Fernet key and must remain stable across restarts.
- `SMARTDESK_EMPLOYEE_USERS_JSON` must be valid JSON containing an array of employee records. Each record must have a valid PBKDF2 hash.
- Set `SMARTDESK_COOKIE_SECURE=true` and `COOKIE_SECURE=true` when serving the application over HTTPS. For local HTTP development, leave them `false`.
- LangSmith tracing is optional. When enabled, trace inputs and outputs are hidden by default in the current configuration.

---

## Setup and Run

### Prerequisites

- Python 3.10 or later (use a Python version compatible with the installed LangChain/LangGraph packages).
- Node.js 18 or later and npm.
- Redis server reachable through `REDIS_URL`.
- OpenAI API key.
- Atlassian Cloud site and OAuth 2.0 (3LO) application for Jira functionality.

### 1. Clone/extract the project

Open a terminal in the project root, where the `backend/`, `frontend/`, and `dataset/` directories are located.

### 2. Create and activate a Python virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install backend dependencies

The project includes `requirements.txt`:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For development tests, also install pytest and coverage tooling if they are not already present:

```bash
python -m pip install pytest pytest-cov httpx
```

### 4. Configure `.env` and employee credentials

1. Create the project-root `.env` using the template above.
2. Generate a password hash using `python -m backend.employee_auth --hash`.
3. Put the generated hash into `SMARTDESK_EMPLOYEE_USERS_JSON` for each employee account.
4. Generate and set `JIRA_TOKEN_ENCRYPTION_KEY`.
5. Verify the Atlassian OAuth callback URL and Jira project/custom-field configuration.

### 5. Start Redis

If Docker is installed:

```bash
docker run --name smartdesk-redis -d --restart unless-stopped -p 6379:6379 redis:7-alpine
```

If the container already exists, start it with:

```bash
docker start smartdesk-redis
```

You can verify Redis without installing `redis-cli` on the host by running:

```bash
docker exec -it smartdesk-redis redis-cli ping
```

Expected response:

```text
PONG
```

Alternatively, use a locally installed Redis server and ensure the `REDIS_URL` matches its host, port, and database.

### 6. Ingest the knowledge base

The FastAPI lifespan synchronizes all `dataset/*.json` files into ChromaDB at application startup. Ingestion uses deterministic record IDs and upserts, so re-running it refreshes existing records rather than duplicating them.

You may also run ingestion manually from the project root:

```bash
python -m backend.data
```

### 7. Start the FastAPI backend (port 8000)

From the project root:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Check the health endpoint:

```text
http://localhost:8000/health
```

The health response reports Redis and ChromaDB availability, collection count, retrieval strategy, and LangSmith tracing status. A `degraded` status means at least one of Redis or ChromaDB is unavailable.

### 8. Install and start the frontend

Open a second terminal:

```bash
cd frontend
npm install
```

Start the Express API gateway on port `3000`:

```bash
npm run server
```

Open a third terminal in `frontend/` and start Vite on port `5173`:

```bash
npm run dev
```

Open the application:

```text
http://localhost:5173
```

Sign in using an employee username and password configured in `SMARTDESK_EMPLOYEE_USERS_JSON`. Connect Jira from the application before using Jira ticket creation or status workflows.

### 9. Frontend production build

From `frontend/`:

```bash
npm run build
npm start
```

The Express server is the frontend API gateway. Configure the production deployment's frontend/backend origins and cookie security settings appropriately; the local Vite development proxy configuration is not a production deployment strategy by itself.

---

## API Endpoints

The following endpoints are implemented in `backend/main.py`:

| Method | Endpoint | Description | Authentication |
|---|---|---|---|
| `GET` | `/health` | Health summary for Redis, ChromaDB, collection count, and tracing | No employee login required |
| `GET` | `/graph` | Returns a Mermaid workflow description | No employee login required |
| `POST` | `/api/auth/login` | Validates employee username/password and sets employee session cookie | Public login endpoint |
| `GET` | `/api/auth/me` | Returns the authenticated employee profile | Employee session required |
| `POST` | `/api/auth/logout` | Clears employee session and disconnects Jira session | Employee session required |
| `GET` | `/api/jira/login` | Starts Atlassian OAuth 2.0 authorization | Employee session required |
| `GET` | `/api/jira/callback` | Completes Atlassian OAuth callback and stores Jira session | Employee session required |
| `GET` | `/api/jira/status` | Returns Jira connection status and site details | Employee session required |
| `POST` | `/api/jira/logout` | Disconnects the current Jira session | Employee session required |
| `POST` | `/chat` | Handles RAG questions, ticket preview/confirm/cancel, and ticket-status/search requests | Employee session required |

The `/chat` request supports fields such as `conversation_id`, `message`, `intent`, `confirm_ticket`, `ticket_description_override`, and `ticket_fields`. The backend derives the employee identity from the authenticated session. The frontend should send the employee's conversation and workflow choices, not treat client-supplied employee identity as authoritative.

---

## Example User Journeys

### 1. Knowledge-base question

**Employee:** “How do I connect to the company VPN?”

**SmartDesk:** Retrieves relevant records from ChromaDB and BM25, combines them using RRF, and generates a grounded answer from the retrieved context with source information.

### 2. Unsupported issue and Jira escalation

**Employee:** “My external monitor keeps flickering. Please raise a ticket.”

**SmartDesk:** Generates a ticket draft and displays an editable preview containing summary, description, employee ID, employee email, and priority. No Jira issue is created at this stage.

**Employee:** Reviews the preview and selects **Confirm**.

**SmartDesk:** Validates the required fields, checks for a likely duplicate, creates the Jira issue if no duplicate is found, and returns the Jira issue key/link. Selecting **Cancel** discards the pending draft.

### 3. Ticket status and details

**Employee:** “What is the status of my tickets?” or “Check SD-12.”

**SmartDesk:** Searches Jira using the employee email, issue key, or supported query; returns matching tickets and provides ticket details and support comments when a ticket is selected. If there are no matching issues, the application displays an explicit no-results message.

### 4. Employee sign-out

**Employee:** Selects Sign out.

**SmartDesk:** Clears the employee session and disconnects the Jira session so a subsequent employee using the same browser does not inherit the previous employee's Jira connection.

---

## Evaluation and Observability

The project contains:

- `backend/evaluation/eval_dataset.py` — evaluation dataset preparation/helpers.
- `backend/evaluation/eval_runner.py` — evaluation runner and orchestration evaluation helpers.
- `backend/tracing.py` — tracing status and decorators.

LangSmith tracing is optional and disabled by default. Configure `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY`, and `LANGSMITH_PROJECT` to enable it. The current backend configuration sets `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` by default to reduce exposure of employee messages and ticket content in traces.

Run the evaluation runner from the project root after configuring its dependencies and LangSmith settings:

```bash
python -m backend.eval_runner
```

Record actual evaluation metrics and test outcomes before claiming measured retrieval accuracy, faithfulness, latency, or end-to-end reliability. The presence of evaluation code does not by itself mean an evaluation has already been run.

---

## Security and Operational Notes

- Never commit `.env`, OpenAI credentials, Atlassian client secrets, Fernet keys, employee password hashes, Redis dumps, or ChromaDB data to a public repository.
- Use a unique, strong employee password and a PBKDF2-SHA256 hash generated by the supplied helper. Do not store plaintext passwords.
- Use HTTPS and secure cookies in deployed environments (`SMARTDESK_COOKIE_SECURE=true` and `COOKIE_SECURE=true`).
- Restrict access to Redis and ChromaDB storage. Do not expose Redis directly to the public internet.
- Keep `JIRA_TOKEN_ENCRYPTION_KEY` stable and securely backed up.
- Configure the Atlassian OAuth callback URL exactly as registered in the Atlassian developer console.
- Ensure the Jira employee-email custom field is present, configured, and searchable in the target Jira project.
- The four included datasets contain 200 records in total. Validate policy text against the organisation's approved HR, IT, onboarding, and payroll policies before production use.
- The code snapshot has not been verified against your live Redis instance, OpenAI account, Atlassian OAuth app, or Jira project. Complete end-to-end tests in a non-production Jira project before rollout.

---

## Troubleshooting

### `OPENAI_API_KEY is not set`

- Confirm `.env` is in the project root (not only in `backend/` or `frontend/`).
- Confirm the variable is named `OPENAI_API_KEY` and has a valid key.
- Restart the FastAPI process after changing `.env`.

### Redis connection errors / `/health` reports Redis unavailable

- Ensure Redis is running and reachable at `REDIS_URL`.
- With Docker, check `docker ps` and run `docker exec -it smartdesk-redis redis-cli ping`.
- If `redis-cli` is not installed on the host, use the Docker command above or install Redis CLI tools; the host-side `redis-cli` command is not required by the application.
- Restart FastAPI after correcting Redis configuration.

### Employee login returns `401` or `Please sign in with your employee username and password`

- Confirm the employee account exists in `SMARTDESK_EMPLOYEE_USERS_JSON`.
- Ensure the username, email, employee ID, and `password_hash` are present and valid JSON.
- Generate the password hash with `python -m backend.employee_auth --hash`; do not paste a plaintext password into the hash field.
- Ensure Redis is available and the browser accepts the session cookie.
- If using HTTPS, set secure-cookie flags appropriately. For local HTTP, keep them `false`.

### Employee login returns `503`

- Inspect the FastAPI terminal logs for the underlying Redis/configuration exception.
- Confirm Redis is running and that `REDIS_URL` is correct.
- Validate `SMARTDESK_EMPLOYEE_USERS_JSON` is valid JSON.

### Jira asks to configure `ATLASSIAN_CLIENT_ID` / `ATLASSIAN_CLIENT_SECRET`

- Confirm both variables are present in the project-root `.env` file.
- Verify there are no spelling mistakes, surrounding unmatched quotes, or blank values.
- Restart the FastAPI process after editing `.env`; Jira OAuth configuration is read when its module is imported.
- Verify the Atlassian OAuth app and callback URL.

### Jira token encryption error

- Set `JIRA_TOKEN_ENCRYPTION_KEY` to a valid Fernet key.
- Do not generate a new key on each application restart.
- If an existing stored Jira session was encrypted with a different/lost key, disconnect and reconnect Jira after setting the correct key.

### Jira ticket creation fails

- Confirm Jira is connected in the application.
- Check `JIRA_PROJECT_KEY` and the configured issue type.
- Verify that the Jira OAuth app has the required read/write scopes and the employee has permission to create issues in the project.
- Confirm `JIRA_EMAIL_FIELD` is a valid custom field ID and is available on the create screen.
- Check the FastAPI log for Jira REST API validation details.

### ChromaDB collection is empty

- Confirm all four JSON files exist under `dataset/` and inspect ingestion logs for parsing or embedding errors.
- Confirm `DATASET_DIR` points to the project-level dataset folder.
- Run `python -m backend.data` from the project root and inspect ingestion logs.
- Check the `/health` response for `knowledge_collection_count`.

---

## Current Implementation Snapshot

| Area | Current implementation |
|---|---|
| Frontend | React + Vite, Express API gateway |
| Backend | FastAPI |
| Orchestration | LangGraph with conversational intent routing |
| Knowledge retrieval | ChromaDB dense retrieval + BM25 + RRF |
| Embeddings / LLM | OpenAI `text-embedding-3-small` / `gpt-4o` |
| Knowledge ingestion | Record-level JSON documents with deterministic IDs and Chroma upserts |
| Conversation/session state | Redis-backed |
| Employee authentication | Username/password, PBKDF2-SHA256 verification, Redis sessions, login throttling |
| Jira authentication | Atlassian OAuth 2.0 (3LO), encrypted Redis token storage |
| Jira operations | Create, duplicate check, search, status, details, comments |
| Ticket safety | Editable preview, explicit confirm/cancel, authenticated employee identity |
| Guardrails/retries | Input guardrails and retry helper |
| Observability/evaluation | Optional LangSmith tracing and evaluation runner |

