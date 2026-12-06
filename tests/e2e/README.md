# SmartDesk browser-to-API end-to-end validation

The pytest suite in `tests/test_api_e2e.py` validates the authenticated browser/API contract and confirms that the authenticated employee identity is passed to the graph. Jira and the LLM are mocked in automated tests so CI never creates real Jira issues.

For a full browser run against the locally running app:

1. Start the stack with `docker compose up --build -d`.
2. Configure a dedicated non-production employee account and a Jira test project.
3. Open `http://localhost:3000`, sign in, and connect a Jira test account.
4. Run the manual browser scenarios in `tests/e2e/scenarios.md`.
5. Use only test issues/project data. Never run ticket-creation tests against production Jira.

The manual browser run is intentionally separate from CI because it requires a browser, employee credentials, OpenAI credentials, and an authorized Jira test site.
