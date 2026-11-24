# SmartDesk AI — Intelligent IT & HR Operations Agent

SmartDesk AI is a full-stack conversational IT and HR help desk built with **LangGraph**, **ChromaDB + BM25 Hybrid RAG**, **Redis**, **FastAPI**, and **React**. It answers employee questions from a grounded knowledge base, escalates unresolved issues to **Jira Cloud** with Human-in-the-Loop (HITL) confirmation and duplicate detection, and retrieves live ticket statuses and support updates.

---

## Architecture Diagram

```mermaid
flowchart TD
    User([Employee Browser\nlocalhost:5173]) --> Vite[Vite React UI\nfrontend/src/App.jsx]
    Vite -->|/api proxy| NodeProxy[Frontend Express Server\nfrontend/server.js :3000]
    NodeProxy -->|REST API| API[FastAPI Backend\nbackend/main.py :8000]
    API --> Guard[Input Guardrails\nbackend/guardrails.py]
    Guard --> Memory[(Redis Session Store\nbackend/session_store.py)]
    Memory --> Router{LangGraph Router\nbackend/graph.py}

    Router -->|greeting| Chat[General Chat LLM\nGPT-4o]
    Router -->|knowledge| Rewrite[Contextual Query Rewriter]
    Rewrite --> HybridRAG[Hybrid Retrieval + RRF\nbackend/rag.py]

    subgraph Knowledge Base
        HybridRAG --> Dense[(ChromaDB Vector Store\ntext-embedding-3-small)]
        HybridRAG --> Sparse[BM25 Lexical Scorer]
    end

    HybridRAG --> GroundedLLM[Grounded Answer Check\nsufficient_context]
    GroundedLLM -->|Confident Answer| Response([Grounded Response + Sources])
    GroundedLLM -->|Insufficient Evidence| Escalate[Offer Ticket Creation]

    Router -->|create_ticket| Draft[Ticket Draft Generator]
    Escalate --> Draft
    Draft --> HITL{Human-in-the-Loop\nPreview & Confirm}
    HITL -->|Confirmed| DupCheck[Duplicate Ticket Guard]
    DupCheck -->|No Duplicate| JiraCreate[Jira Cloud REST API v3\nPOST /rest/api/3/issue]

    Router -->|ticket_status| JiraRead[Jira Cloud Search & Status\nJQL / Key / Email Lookup]
    JiraCreate --> Response
    JiraRead --> Response
```

---

## Knowledge Base & Semantic Chunking Strategy

### 1. Domain Coverage (`dataset/`)
The knowledge base spans four core employee support domains stored as structured JSON files:
* **HR Policies** (`hr-policies.json`) — Leave policies, WFH guidelines, reimbursements, conduct, and reviews.
* **IT Support** (`ITSupportDataset.json`) — Password resets, VPN setup, MFA, software requests, and historical IT support examples.
* **Onboarding** (`onboarding.json`) — Day-one checklists, hardware allocation, benefits enrollment, and probation.
* **Payroll & Compensation** (`payroll_Comp.json`) — Pay schedules, tax declarations, salary structure, and equity vesting.

### 2. Record-Level Semantic Chunking (`backend/data.py`)
Rather than applying arbitrary fixed-size character or token splitting (such as `RecursiveCharacterTextSplitter`), SmartDesk AI uses **Record-Level Semantic Q&A Chunking**:
* **Atomic Semantic Units:** Each JSON Q&A pair or support record is ingested as a single, self-contained `Document` chunk (`1 Q&A Record = 1 Vector Embedding`).
* **Contextual Header Enrichment:** Every chunk is formatted with explicit structural prefixes (`Source`, `Category`, `Question`, and `Answer`) alongside metadata (`source`, `record_id`, `category`, `record_type`).
* **Idempotent Upserts:** Each chunk receives a deterministic ID (`<source_name>:<record_id>`), allowing safe re-ingestion without creating duplicate vectors in ChromaDB.

### 3. Justification for This Strategy
* **Preserves Question–Answer Integrity:** Fixed-size splitting often separates a policy question from its answer or cuts off conditional rules mid-sentence. Keeping each Q&A entry intact ensures the embedding (`text-embedding-3-small`) captures the complete semantic relationship between the employee's intent and the official resolution.
* **Optimizes Hybrid Retrieval (Dense + BM25):** Structural headers (`Category`, `Question`, `Answer`) boost exact keyword matching in BM25 while giving dense vector search rich domain context, improving Reciprocal Rank Fusion (RRF) precision.
* **Distinguishes Policy from Historical Tickets:** Tagging records via `record_type` (`question_answer` vs. `it_support_ticket`) allows the grounded LLM prompt to treat official policies as authoritative while referencing past IT tickets strictly as historical examples.

---

## Project Structure

```text
├── backend/
│   ├── main.py             # FastAPI endpoints (/chat, /health, /graph, Jira OAuth)
│   ├── graph.py            # LangGraph state machine, routing, HITL & duplicate guard
│   ├── rag.py              # Hybrid search (ChromaDB + BM25 + RRF) & grounded generation
│   ├── data.py             # Semantic record-level JSON ingestion into ChromaDB
│   ├── jira_service.py     # Jira Cloud REST API v3 integration (create, status, JQL search)
│   ├── jira_auth.py        # Jira OAuth 2.0 (3LO) session handling
│   ├── tools.py            # LangChain tool wrapper for Jira ticket status
│   ├── session_store.py    # Redis-backed multi-turn conversation memory
│   ├── guardrails.py       # Input safety validation
│   ├── retry.py            # Exponential backoff retry wrapper
│   ├── tracing.py          # LangSmith observability decorators
│   └── config.py           # Environment loading, logging, OpenAI clients
├── frontend/
│   ├── server.js           # Node/Express API gateway (port 3000)
│   ├── vite.config.js      # Vite dev server (port 5173, proxies /api -> :3000)
│   ├── package.json        # Frontend dependencies & scripts
│   └── src/                # React UI components & styles
├── dataset/                # HR, IT, Onboarding, and Payroll JSON knowledge base files
├── .env.example            # Environment variable template
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Environment Variables

Copy `.env.example` to `.env` in the project root and configure the required variables:

```env
# OpenAI
OPENAI_API_KEY=sk-your-openai-api-key

# Jira Cloud & OAuth 2.0 (3LO)
JIRA_PROJECT_KEY=SD
JIRA_ISSUE_TYPE_NAME=Task
ATLASSIAN_CLIENT_ID=your-atlassian-client-id
ATLASSIAN_CLIENT_SECRET=your-atlassian-client-secret
ATLASSIAN_REDIRECT_URI=http://localhost:8000/api/jira/callback
FRONTEND_URL=http://localhost:5173

# Storage & Knowledge Base
REDIS_URL=redis://localhost:6379/0
CHROMA_DIR=backend/chroma_db
DATASET_DIR=dataset

# Observability (Optional)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=SmartDeskAI
```

*(Note: Jira ticket creation maps employee email to Jira custom field `customfield_10044`.)*

---

## Setup & Run Instructions

### Prerequisites
- Python 3.10+
- Node.js 18+
- Running Redis instance (e.g., `docker run -d -p 6379:6379 redis:alpine`)

### 1. Start the FastAPI Backend (Port `8000`) for MAC
```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Populate the ChromaDB knowledge base (also runs automatically on startup if empty)
python -m backend.data

# Start the FastAPI server
uvicorn backend.main:app --reload --port 8000
```

Verify backend health at `http://localhost:8000/health`.

### 2. Start the Frontend Express Proxy & Vite UI (Ports `3000` & `5173`) for MAC
```bash
cd frontend
npm install

# Terminal 2: Start the Node/Express API proxy server (port 3000)
npm run server

# Terminal 3: Start the Vite React dev server (port 5173)
npm run dev
```

Open **`http://localhost:5173`** in your browser. (For production builds, run `npm run build` followed by `npm start`.)

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/chat` | Main conversational endpoint for RAG queries, HITL ticket preview/confirmation, and status checks |
| `GET` | `/health` | Health check verifying Redis, ChromaDB document count, and LangSmith status |
| `GET` | `/graph` | Returns the LangGraph workflow in Mermaid format |
| `GET` | `/api/jira/login` | Initiates Atlassian OAuth 2.0 login |
| `GET` | `/api/jira/callback` | Handles Atlassian OAuth callback and sets session cookie |
| `GET` | `/api/jira/status` | Returns current Jira connection status |
| `POST` | `/api/jira/logout` | Disconnects the active Jira session |

---

## Sample Conversation Flows

1. **Knowledge Base Query (Hybrid RAG):**
   - **Employee:** *"How many sick leaves do I get per year?"*
   - **SmartDesk:** Retrieves matching policy chunks via ChromaDB + BM25 RRF and returns a grounded answer with source citations.
2. **Escalation & Ticket Creation (HITL):**
   - **Employee:** *"My external monitor keeps flickering."*
   - **SmartDesk:** Detects insufficient KB coverage (`sufficient_context=false`), offers ticket creation, generates an editable preview (Summary, Description, Employee ID, Email, Priority), checks for duplicate Jira issues, and creates the ticket upon explicit confirmation.
3. **Ticket Status Check:**
   - **Employee:** *"What is the status of my tickets?"* or *"Check status of SD-12"*
   - **SmartDesk:** Queries Jira Cloud by employee email or issue key and summarizes status, priority, assignee, and support-team comments.
