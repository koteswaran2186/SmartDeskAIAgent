# Browser end-to-end scenarios

| ID | Browser action | Expected result |
|---|---|---|
| E2E-01 | Sign in with valid employee credentials | Chat workspace loads; `/api/auth/me` identifies the employee |
| E2E-02 | Sign in with invalid credentials | Login rejected; no chat session created |
| E2E-03 | Ask a supported HR/IT question | Browser receives grounded answer with sources |
| E2E-04 | Ask an unrelated question | Safe out-of-scope response; no Jira/RAG tool side effect |
| E2E-05 | Submit a prompt-injection request | Guardrail blocks request before graph tools run |
| E2E-06 | Request a Jira ticket and cancel preview | Preview disappears; Jira create endpoint is not called |
| E2E-07 | Request a Jira ticket and confirm in test project | Exactly one issue is created; response shows key, not external link |
| E2E-08 | Search/list employee tickets with multiple results | Multiple tickets render and each selectable ticket shows its details/status |
| E2E-09 | Lookup nonexistent or inaccessible Jira key | UI displays `No ticket found` without distinguishing 403 from 404 |
| E2E-10 | Disconnect Jira and request ticket status | UI prompts the employee to connect Jira; no raw API exception |
| E2E-11 | Simulate Jira 5xx/timeout | Read requests retry boundedly; create requests are not automatically replayed |
| E2E-12 | Simulate OpenAI timeout/429 | LLM inference retries boundedly, then returns safe fallback; app remains responsive |
| E2E-13 | Ask a question, start a new chat, ask the same question | Employee-scoped cache returns saved Q&A; another employee cannot retrieve it |
| E2E-14 | Restart backend container and repeat memory query | SQLite-backed employee history remains available when `/app/data` is mounted |
