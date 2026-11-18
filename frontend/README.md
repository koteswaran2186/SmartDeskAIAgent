# SmartDesk AI – React + Node.js frontend

This frontend is a test console for the Phase 1 LangGraph FastAPI backend.

## Architecture

Browser (React + Vite) -> Node.js/Express proxy -> FastAPI `/chat` and `/health` -> LangGraph -> existing RAG -> ChromaDB.

Node/Express acts as a same-origin API proxy. It does not replace the Python FastAPI/LangGraph backend.

## Requirements

- Node.js 20 or newer (uses built-in `fetch`)
- Python backend already running at `http://127.0.0.1:8000`

## Run

1. Extract this ZIP.
2. In the extracted folder:

```bash
npm install
cp .env.example .env
```

3. Start the Node proxy in terminal 1:

```bash
npm run server
```

4. Start React/Vite in terminal 2:

```bash
npm run dev
```

5. Open `http://localhost:5173`.

The Vite dev server forwards `/api` calls to the Node server on port 3000. Node forwards them to FastAPI using `BACKEND_URL`.

## Test cases

Select a route from **Test route / intent**:

- Knowledge base: asks the existing RAG pipeline to retrieve relevant context from ChromaDB and generate an answer.
- Create ticket: verifies that LangGraph routes to the create-ticket placeholder. It does NOT create a Jira issue.
- Ticket status: verifies that LangGraph routes to the status placeholder. It does NOT query Jira.
- Other: verifies the clarification branch.

Try sample prompts from the welcome screen. The optional employee email is passed to FastAPI.

The UI displays:
- FastAPI connectivity and ChromaDB collection record count (if returned by `/health`)
- conversation ID
- assistant response type
- retrieved source information returned by the backend
- retrieved document count, if returned by the backend
- explicit warnings for placeholder Jira routes

## Important Phase 1 limitation

The backend currently takes `intent` from the request. This UI therefore includes a route selector for testing. It is not automatic intent classification. When the LLM intent classifier is implemented, remove the route selector and stop sending `intent` from the browser.

The frontend expects the backend contract from the supplied Phase 1 implementation:

`POST /chat`
```json
{
  "conversation_id": "uuid",
  "message": "How do I reset my password?",
  "intent": "knowledge",
  "employee_email": "employee@example.com"
}
```

`GET /health`

## Production build

```bash
npm run build
```

The output is generated in `dist/`. For production deployment, serve the built React assets through a static web server or add static hosting to Express and configure `BACKEND_URL` securely. Do not expose backend API keys in frontend environment variables.
