import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Bot,
  CircleAlert,
  FileText,
  Send,
  ShieldCheck,
  Ticket,
  UserRound,
  Wifi,
  WifiOff,
} from "lucide-react";

/** Create a unique identifier for a new chat conversation. */
const newConversationId = () =>
  globalThis.crypto?.randomUUID?.() ||
  `sd-${Date.now()}-${Math.random().toString(16).slice(2)}`;

/** Implement the readResponse operation used by this module. */
function readResponse(payload) {
  const response =
    typeof payload === "string"
      ? payload
      : payload?.answer ||
    payload?.message ||
    payload?.detail ||
    payload?.response?.answer ||
        JSON.stringify(payload, null, 2);

  // Source metadata is rendered separately as readable citations below.
  return String(response).replace(/\s*\[Source:\s*[^\]]+\]/gi, "").trim();
}

/** Format a timestamp for display in the employee interface. */
const fmtDate = (value) =>
  value ? new Date(value).toLocaleString() : "Not available";

const ui = {
  card: {
    border: "1px solid rgba(128,128,128,.35)",
    borderRadius: 10,
    padding: "12px 14px",
    marginTop: 10,
  },
  row: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: 10,
    flexWrap: "wrap",
  },
  muted: { opacity: 0.75 },
  pre: { whiteSpace: "pre-wrap", wordBreak: "break-word", margin: "6px 0 0" },
  grid: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
    gap: "6px 16px",
    margin: "10px 0",
  },
};

/** Implement the getStatusLabel operation used by this module. */
function getStatusLabel(status, category) {
  const raw = String(status || "").trim();
  const normalized = raw.toLowerCase().replace(/[ _]+/g, "-");
  const categoryName = String(category || "").toLowerCase();
  if (
    categoryName === "done" ||
    ["done", "closed", "resolved", "complete", "completed"].includes(normalized)
  )
    return "Done";
  if (normalized.includes("review")) return "In-Review";
  if (
    categoryName === "in progress" ||
    categoryName === "indeterminate" ||
    normalized.includes("progress") ||
    normalized.includes("development") ||
    normalized === "doing"
  )
    return "In-Progress";
  return raw || "Unknown";
}

/** Implement the statusColors operation used by this module. */
function statusColors(category, status) {
  const label = getStatusLabel(status, category);
  if (label === "Done")
    return { background: "rgba(34,160,90,.18)", color: "#22a05a" };
  if (label === "In-Progress" || label === "In-Review")
    return { background: "rgba(50,120,230,.18)", color: "#3a7be0" };
  return { background: "rgba(128,128,128,.22)", color: "inherit" };
}

/** Implement the StatusBadge operation used by this module. */
function StatusBadge({ status, category }) {
  return (
    <span
      className="ticket-status-badge"
      style={{
        ...statusColors(category, status),
        padding: "2px 10px",
        borderRadius: 999,
        fontSize: 12,
        fontWeight: 600,
      }}
    >
      {getStatusLabel(status, category)}
    </span>
  );
}

/** Implement the TicketSelection operation used by this module. */
function TicketSelection({ tickets, onSelect }) {
  return (
    <div className="ticket-status-list">
      {tickets.map((ticket, index) => (
        <button
          type="button"
          className="ticket-status-item"
          style={{ ...ui.card, width: "100%", textAlign: "left", cursor: "pointer", color: "inherit", background: "transparent" }}
          key={ticket.key || ticket.id}
          onClick={() => onSelect?.(ticket)}
          aria-label={`View details for ${ticket.key || `ticket ${index + 1}`}`}
        >
          <div style={ui.row}>
            <div>
              <span style={ui.muted}>{index + 1}.</span>{" "}
              <strong>{ticket.key}</strong>{" "}
              <StatusBadge
                status={ticket.status}
                category={ticket.status_category}
              />
            </div>
          </div>
          <p>{ticket.summary || "(No summary)"}</p>
          <small>
            Priority: {ticket.priority || "Not set"} · Created:{" "}
            {fmtDate(ticket.created)} · Updated: {fmtDate(ticket.updated)}
          </small>
        </button>
      ))}
    </div>
  );
}

/** Implement the TicketDetails operation used by this module. */
function TicketDetails({ ticket }) {
  const comments = ticket.comments || [];
  return (
    <div className="ticket-details" style={ui.card}>
      <div style={ui.row}>
        <div>
          <strong>{ticket.key}</strong>{" "}
          <StatusBadge
            status={ticket.status}
            category={ticket.status_category}
          />
        </div>
      </div>
      <h4 style={{ margin: "10px 0 0" }}>{ticket.summary || "(No summary)"}</h4>
      <div style={ui.grid}>
        <small>
          <b>Priority:</b> {ticket.priority || "Not set"}
        </small>
        <small>
          <b>Type:</b> {ticket.issue_type || "Not set"}
        </small>
        <small>
          <b>Assigned to:</b> {ticket.assignee || "Not assigned yet"}
        </small>
        <small>
          <b>Created:</b> {fmtDate(ticket.created)}
        </small>
        <small>
          <b>Last updated:</b> {fmtDate(ticket.updated)}
        </small>
        {ticket.resolved && (
          <small>
            <b>Resolved:</b> {fmtDate(ticket.resolved)}
          </small>
        )}
      </div>
      <strong>Description</strong>
      <p style={ui.pre}>
        {ticket.description || "No description was provided."}
      </p>
      <div style={{ marginTop: 14 }}>
        <strong>Updates from the support team ({comments.length})</strong>
      </div>
      {ticket.comments_error && (
        <p style={ui.muted}>
          Comments could not be loaded: {ticket.comments_error}
        </p>
      )}
      {!ticket.comments_error && comments.length === 0 && (
        <p style={ui.muted}>
          No comments yet. The support team has not replied.
        </p>
      )}
      {comments.map((comment) => (
        <div
          key={comment.id}
          style={{
            borderLeft: "3px solid rgba(128,128,128,.45)",
            paddingLeft: 10,
            marginTop: 10,
          }}
        >
          <div>
            <strong>{comment.author}</strong>{" "}
            <small style={ui.muted}>
              {comment.from_support ? "Support team" : "You"} ·{" "}
              {fmtDate(comment.created)}
            </small>
          </div>
          <p style={ui.pre}>{comment.body}</p>
        </div>
      ))}
    </div>
  );
}

/** Implement the AssistantContent operation used by this module. */
function AssistantContent({ payload }) {
  const [ticketSummary, setTicketSummary] = useState(
    payload?.ticket_preview?.summary || "",
  );
  const [ticketDescription, setTicketDescription] = useState(
    payload?.ticket_preview?.description || "",
  );
  const [employeeId, setEmployeeId] = useState(
    payload?.ticket_preview?.employee_id || "",
  );
  const [employeeEmail, setEmployeeEmail] = useState(
    payload?.ticket_preview?.employee_email || "",
  );
  const [priority, setPriority] = useState(
    payload?.ticket_preview?.priority || "Medium",
  );
  const [labels, setLabels] = useState(
    (payload?.ticket_preview?.labels || []).join(", "),
  );
  const [fieldErrors, setFieldErrors] = useState(payload?.field_errors || {});
/** Implement the type operation used by this module. */
  const type = payload?.type || "assistant";
/** Implement the updateRequiredField operation used by this module. */
  const updateRequiredField = (field, setter) => (value) => {
    setter(value);
    setFieldErrors((current) => {
      if (!current[field]) return current;
      const next = { ...current };
      delete next[field];
      return next;
    });
  };
  
  const answer = readResponse(payload);
  const isEscalation = type === "escalation";

  // Keep empty Jira searches intentionally minimal: no status heading,
  // key-entry form, or secondary controls should appear.
  if (
    type === "ticket_status" &&
    (!Array.isArray(payload?.tickets) || payload.tickets.length === 0)
  ) {
    const emptyMessage =
      payload.lookup === "employee_email"
        ? "No such tickets are associated with email-id"
        : "There are no Jira tickets matching with issue description";
    return <p className="answer-text jira-empty-result">{emptyMessage}</p>;
  }
  return (
    <div className="assistant-content">
      {answer?.trim() && (
        <p className="answer-text">{answer.trim()}</p>
      )}
      {Array.isArray(payload?.sources) && payload.sources.length > 0 && !payload?.escalate && (
        <section className="answer-sources" aria-label="Knowledge sources" style={{ marginTop: 12, paddingTop: 8, borderTop: "1px solid rgba(128,128,128,.25)" }}>
          <strong style={{ fontSize: 12 }}>Sources</strong>
          <ul style={{ margin: "6px 0 0", paddingLeft: 20 }}>
            {[...new Map(payload.sources.map((source) => {
              const label = `${source.display_source || source.source || "Employee Knowledge Base"}${source.category && source.category !== "General" ? ` · ${source.category}` : ""}`;
              return [label.toLowerCase(), { ...source, _displayLabel: label }];
            })).values()].slice(0, 3).map((source, index) => (
              <li key={`${source.source_group || source.source || "source"}-${source.category || index}`} style={{ fontSize: 12, opacity: .82, marginTop: 3 }}>
                {source._displayLabel}
              </li>
            ))}
          </ul>
        </section>
      )}
      {isEscalation && payload?.message && (
        <p className="answer-text escalation-offer">{payload.message}</p>
      )}
      
      {payload?.type === "ticket_confirmation" && payload?.ticket_preview && (
        <div className="ticket-preview">
          <label className="ticket-description-label">Issue summary *</label>
          <input
            className={`ticket-description-edit ${fieldErrors.summary ? "ticket-field-invalid" : ""}`}
            value={ticketSummary}
            aria-invalid={!!fieldErrors.summary}
            aria-describedby={
              fieldErrors.summary ? "ticket-summary-error" : undefined
            }
            onChange={(e) =>
              updateRequiredField("summary", setTicketSummary)(e.target.value)
            }
          />
          {fieldErrors.summary && (
            <small
              id="ticket-summary-error"
              className="ticket-field-error"
              role="alert"
            >
              {fieldErrors.summary}
            </small>
          )}
          <label className="ticket-description-label">
            Issue description *
          </label>
          <textarea
            className={`ticket-description-edit ${fieldErrors.description ? "ticket-field-invalid" : ""}`}
            value={ticketDescription}
            aria-invalid={!!fieldErrors.description}
            aria-describedby={
              fieldErrors.description ? "ticket-description-error" : undefined
            }
            onChange={(e) =>
              updateRequiredField(
                "description",
                setTicketDescription,
              )(e.target.value)
            }
            rows={5}
          />
          {fieldErrors.description && (
            <small
              id="ticket-description-error"
              className="ticket-field-error"
              role="alert"
            >
              {fieldErrors.description}
            </small>
          )}
          <label className="ticket-description-label">Employee ID (optional)</label>
          <input
            className={`ticket-description-edit ${fieldErrors.employee_id ? "ticket-field-invalid" : ""}`}
            value={employeeId}
            aria-invalid={!!fieldErrors.employee_id}
            aria-describedby={
              fieldErrors.employee_id ? "ticket-employee-id-error" : undefined
            }
            onChange={(e) =>
              updateRequiredField("employee_id", setEmployeeId)(e.target.value)
            }
            placeholder="Enter employee ID if available"
          />
          {fieldErrors.employee_id && (
            <small
              id="ticket-employee-id-error"
              className="ticket-field-error"
              role="alert"
            >
              {fieldErrors.employee_id}
            </small>
          )}
          <label className="ticket-description-label">Employee Email *</label>
          <input
            className={`ticket-description-edit ${fieldErrors.employee_email ? "ticket-field-invalid" : ""}`}
            type="email"
            value={employeeEmail}
            aria-invalid={!!fieldErrors.employee_email}
            aria-describedby={
              fieldErrors.employee_email
                ? "ticket-employee-email-error"
                : undefined
            }
            onChange={(e) =>
              updateRequiredField(
                "employee_email",
                setEmployeeEmail,
              )(e.target.value)
            }
            placeholder="Enter your employee email"
          />
          {fieldErrors.employee_email && (
            <small
              id="ticket-employee-email-error"
              className="ticket-field-error"
              role="alert"
            >
              {fieldErrors.employee_email}
            </small>
          )}
          <label className="ticket-description-label">Priority</label>
          <select
            className="ticket-description-edit"
            value={priority}
            onChange={(e) => setPriority(e.target.value)}
          >
            {["Low", "Medium", "High", "Critical"].map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
          <label className="ticket-description-label">Labels (comma-separated)</label>
          <input
            className="ticket-description-edit"
            value={labels}
            onChange={(e) => setLabels(e.target.value)}
            placeholder="e.g. IT, VPN, hardware"
          />
          <p>
            <b>Category:</b> {payload.ticket_preview.category}
          </p>
          <div className="ticket-actions">
            <button
              type="button"
              onClick={() =>
                payload.onConfirm?.({
                  summary: ticketSummary,
                  description: ticketDescription,
                  employee_id: employeeId,
                  employee_email: employeeEmail,
                  priority,
                  labels: labels
                    .split(",")
                    .map((x) => x.trim())
                    .filter(Boolean),
                })
              }
            >
              Confirm and create Jira ticket
            </button>
            <button
              type="button"
              className="cancel-ticket"
              onClick={() => payload.onCancel?.()}
            >
              Cancel
            </button>
          </div>
        </div>
      )}
      {payload?.type === "duplicate_ticket_found" &&
        payload?.duplicate_ticket && (
          <div className="ticket-created-result duplicate-ticket-result">
            <strong>Existing Jira ticket found — no new ticket created</strong>
            <p>{payload.message}</p>
            <p>
              Existing ticket: <strong>{payload.duplicate_ticket.key}</strong>
            </p>
            <p>
              Status:{" "}
              <StatusBadge
                status={payload.duplicate_ticket.status}
                category={payload.duplicate_ticket.status_category}
              />
            </p>
            {payload.duplicate_ticket.summary && (
              <p>Summary: {payload.duplicate_ticket.summary}</p>
            )}
            {payload.duplicate_ticket.assignee && (
              <p>Assignee: {payload.duplicate_ticket.assignee}</p>
            )}
          </div>
        )}
      {payload?.type === "ticket_created" && payload?.ticket && (
        <div className="ticket-created-result">
          <strong>Jira ticket created successfully</strong>
          <p>Ticket ID: {payload.ticket.id}</p>
          <p>
            Ticket key: <strong>{payload.ticket.key}</strong>
          </p>
          <p>
            Status:{" "}
            <StatusBadge
              status={payload.ticket.status || "Created"}
              category={payload.ticket.status_category}
            />
          </p>
        </div>
      )}
      {payload?.type === "ticket_status" && Array.isArray(payload.tickets) && payload.tickets.length > 0 && (
        <div className="ticket-results">
          <h4>Matching Jira tickets ({payload.tickets.length})</h4>
          <p>Select a ticket to view its latest status, description and support-team comments.</p>
          <TicketSelection tickets={payload.tickets} onSelect={payload.onSelectTicket} />
        </div>
      )}
      {payload?.type === "ticket_details" && payload.ticket && (
        <TicketDetails ticket={payload.ticket} />
      )}
      {payload?.type === "ticket_status_error" && (
        <div className="notice">
          <Activity size={16} /> {payload.message}
        </div>
      )}
      {payload?.type === "escalation" && (
        <div className="ticket-actions">
          <button type="button" onClick={() => payload.onEscalationConsent?.(true)}>Yes, prepare a Jira ticket</button>
          <button type="button" className="cancel-ticket" onClick={() => payload.onEscalationConsent?.(false)}>No, cancel</button>
        </div>
      )}
      {payload?.type === "request_email" && (
        <div className="notice">
          <p>{payload.message}</p>
        </div>
      )}
    </div>
  );
}

/** Implement the EmployeeLogin operation used by this module. */
function EmployeeLogin({ onAuthenticated }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  async function submit(event) {
    event.preventDefault();
    if (submitting) return;
    setSubmitting(true);
    setError("");
    try {
      const response = await fetch("/api/auth/login", {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      const contentType = response.headers.get("content-type") || "";
      const responseText = await response.text();
      let data;
      if (contentType.includes("application/json")) {
        try { data = JSON.parse(responseText); }
        catch { throw new Error("The authentication API returned invalid JSON. Check the Node proxy and FastAPI logs."); }
      } else {
        const preview = responseText.slice(0, 160).replace(/\s+/g, " ");
        throw new Error(
          `Employee login received HTML instead of JSON (HTTP ${response.status}). ` +
          "Confirm FastAPI is running on port 8000, Node proxy on port 3000, and open the Vite app on port 5173. " +
          `Response: ${preview}`
        );
      }
      if (!response.ok) throw new Error(data.detail || data.message || "Sign-in failed.");
      setPassword("");
      onAuthenticated(data.employee);
    } catch (err) {
      setError(err.message || "Unable to sign in. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", padding: 24, background: "var(--app-bg, #f5f7fb)" }}>
      <form onSubmit={submit} style={{ width: "min(420px, 100%)", boxSizing: "border-box", background: "var(--panel-bg, #fff)", border: "1px solid rgba(128,128,128,.25)", borderRadius: 16, padding: 28, boxShadow: "0 16px 45px rgba(20,35,60,.08)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 24 }}>
          <div className="brand-icon"><Bot size={24} /></div>
          <div><h2 style={{ margin: 0 }}>SmartDesk AI</h2><small style={{ opacity: .7 }}>Employee sign in</small></div>
        </div>
        <label style={{ display: "block", fontWeight: 600, marginBottom: 6 }} htmlFor="employee-username">Username</label>
        <input id="employee-username" autoComplete="username" required value={username} onChange={(e) => setUsername(e.target.value)} style={{ width: "100%", boxSizing: "border-box", padding: "12px 13px", borderRadius: 8, border: "1px solid #cbd2df", marginBottom: 16, font: "inherit" }} />
        <label style={{ display: "block", fontWeight: 600, marginBottom: 6 }} htmlFor="employee-password">Password</label>
        <input id="employee-password" type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} style={{ width: "100%", boxSizing: "border-box", padding: "12px 13px", borderRadius: 8, border: "1px solid #cbd2df", marginBottom: 16, font: "inherit" }} />
        {error && <div role="alert" style={{ color: "#b42318", marginBottom: 14, fontSize: 14 }}>{error}</div>}
        <button type="submit" disabled={submitting || !username.trim() || !password} style={{ width: "100%", padding: 12, border: 0, borderRadius: 8, background: "#245bd6", color: "white", fontWeight: 700, cursor: submitting ? "wait" : "pointer" }}>{submitting ? "Signing in…" : "Sign in"}</button>
        <p style={{ fontSize: 12, opacity: .68, marginTop: 16, lineHeight: 1.5 }}>Use the employee account provided by your SmartDesk administrator.</p>
      </form>
    </div>
  );
}

/** Implement the App operation used by this module. */
export default function App() {
  const [authLoading, setAuthLoading] = useState(true);
  const [employee, setEmployee] = useState(null);
  const [jiraStatus, setJiraStatus] = useState({
    connected: false,
    site_name: null,
  });
  const [input, setInput] = useState("");
  const [conversationId] = useState(newConversationId);
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState({
    loading: true,
    ok: false,
    detail: "Checking backend…",
  });
  const [apiError, setApiError] = useState("");
  const bottomRef = useRef(null);

  async function checkHealth() {
    setHealth({ loading: true, ok: false, detail: "Checking backend…" });
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      if (!response.ok)
        throw new Error(
          data.detail || data.message || `HTTP ${response.status}`,
        );
      setHealth({
        loading: false,
        ok: data.status === "ok" || data.status === "degraded",
        detail:
          data.status === "ok"
            ? "FastAPI connected"
            : data.status === "degraded"
              ? "Backend connected · dependency degraded"
              : "Backend unavailable",
        count: data.knowledge_collection_count,
      });
    } catch (error) {
      setHealth({ loading: false, ok: false, detail: error.message });
    }
  }

  async function checkJiraStatus() {
    try {
      const r = await fetch("/api/jira/status", { credentials: "include" });
      const d = await r.json();
      setJiraStatus(d);
    } catch {
      setJiraStatus({ connected: false });
    }
  }
  useEffect(() => {
    let active = true;
    fetch("/api/auth/me", { credentials: "include" })
      .then((response) => response.ok ? response.json() : null)
      .then((data) => {
        if (!active) return;
        setEmployee(data?.employee || null);
        setAuthLoading(false);
        if (data?.employee) {
    checkHealth();
    checkJiraStatus();
        }
      })
      .catch(() => {
        if (active) {
          setEmployee(null);
          setAuthLoading(false);
        }
      });
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (
      new URLSearchParams(window.location.search).get("jira") === "connected"
    ) {
      checkJiraStatus();
      window.history.replaceState({}, "", window.location.pathname);
    }
  }, []);
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function sendMessage(event) {
    event?.preventDefault();
    const message = input.trim();
    if (!message || busy) return;

/** Implement the userMessage operation used by this module. */
    const userMessage = { role: "user", text: message, intent: "auto" };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");
    setBusy(true);
    setApiError("");

    await callChat({ message, confirm_ticket: null });
  }

  async function callChat({
    message,
    intent: requestIntent = "knowledge",
    confirm_ticket = null,
    ticket_description_override = null,
    ticket_fields = null,
    replaceTicketReview = false,
  }) {
    setBusy(true);
    setApiError("");
    try {
      const requestBody = JSON.stringify({
        conversation_id: conversationId,
        message,
        intent: requestIntent,
        confirm_ticket,
        ticket_description_override,
        ticket_fields,
      });
      let response;
      let data;
      // Ticket creation confirmation is never automatically replayed: a network
      // timeout could occur after Jira has already created the issue.
      const mayRetry = confirm_ticket !== true;
      const retryableStatuses = [408, 425, 429, 500, 502, 503, 504];
      for (let attempt = 1; attempt <= (mayRetry ? 3 : 1); attempt++) {
        try {
          response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "include",
            body: requestBody,
          });
          const raw = await response.text();
          try {
            data = raw ? JSON.parse(raw) : {};
          } catch {
            data = {
              detail: raw || `Unexpected server response (${response.status})`,
            };
          }
          if (response.ok) break;
          if (
            !mayRetry ||
            !retryableStatuses.includes(response.status) ||
            attempt === 3
          ) {
            throw new Error(
              data.detail ||
                data.message ||
                `Request failed (${response.status})`,
            );
          }
          const retryAfter = Number(response.headers.get("Retry-After"));
          const delay =
            Number.isFinite(retryAfter) && retryAfter > 0
              ? Math.min(retryAfter * 1000, 5000)
              : Math.min(700 * 2 ** (attempt - 1), 3000);
          await new Promise((resolve) => setTimeout(resolve, delay));
        } catch (requestError) {
          if (
            requestError.message &&
            !/fetch|network|load failed/i.test(requestError.message)
          )
            throw requestError;
          if (!mayRetry || attempt === 3)
            throw new Error(
              "Network connection failed. Please check that the backend is running and try again.",
            );
          await new Promise((resolve) =>
            setTimeout(resolve, Math.min(700 * 2 ** (attempt - 1), 3000)),
          );
        }
      }
      if (!response?.ok)
        throw new Error(
          data?.detail ||
            data?.message ||
            "The request could not be completed.",
        );
/** Implement the payload operation used by this module. */
      const payload = { ...data };
      if (data.type === "ticket_confirmation") {
        payload.onConfirm = (fields) =>
          callChat({
            message: "Confirm Jira ticket creation",
            confirm_ticket: true,
            ticket_fields: fields,
            replaceTicketReview: true,
          });
        payload.onCancel = () => {
          // Remove the review card immediately so it cannot remain actionable
          // while the cancellation request is being processed.
          setMessages((prev) => {
            let reviewIndex = -1;
            for (let i = prev.length - 1; i >= 0; i--) {
              if (
                prev[i].role === "assistant" &&
                prev[i].payload?.type === "ticket_confirmation"
              ) {
                reviewIndex = i;
                break;
              }
            }
            return reviewIndex < 0
              ? prev
              : prev.filter((_, index) => index !== reviewIndex);
          });
          callChat({
            message: "Cancel Jira ticket creation",
            confirm_ticket: false,
          });
        };
      }
      if (data.type === "jira_not_connected") {
        payload.onConnectJira = () => {
          window.location.href = "/api/jira/login";
        };
      }
      if (data.type === "ticket_created") {
        payload.onCheckStatus = (key) =>
          callChat({
            message: `Check Jira ticket status for ${key}`,
            intent: "ticket_status",
          });
      }
      if (data.type === "ticket_details") {
        payload.onRefreshTicket = (key) =>
          callChat({
            message: `Refresh Jira ticket status and comments for ${key}`,
            intent: "ticket_status",
          });
      }
      if (data.type === "ticket_status") {
        payload.onSelectTicket = (ticket) => callChat({
          message: `Show details and comments for ${ticket.key}`,
          intent: "ticket_status",
        });
      }
      if (data.type === "escalation") {
        payload.onEscalationConsent = (approved) => callChat({
          message: approved ? "yes" : "no",
        });
      }
      setMessages((prev) => {
        const createdMessage = { role: "assistant", payload };
        // A disconnected/expired Jira session invalidates any ticket preview.
        // Remove every stale preview card so the employee sees only the
        // connection prompt and must submit a fresh request after OAuth.
        if (data.type === "jira_not_connected") {
/** Implement the withoutTicketPreviews operation used by this module. */
          const withoutTicketPreviews = prev.filter(
            (item) =>
              !(
                item.role === "assistant" &&
                item.payload?.type === "ticket_confirmation"
              ),
          );
          return [...withoutTicketPreviews, createdMessage];
        }

        if (
          replaceTicketReview &&
          [
            "ticket_created",
            "duplicate_ticket_found",
            "ticket_cancelled",
          ].includes(data.type)
        ) {
/** Implement the next operation used by this module. */
          const next = [...prev];
/** Implement the reviewIndex operation used by this module. */
          const reviewIndex = next.findLastIndex(
            (item) =>
              item.role === "assistant" &&
              item.payload?.type === "ticket_confirmation",
          );
          if (reviewIndex >= 0) next[reviewIndex] = createdMessage;
          else next.push(createdMessage);
          return next;
        }
        return [...prev, createdMessage];
      });
    } catch (error) {
      setApiError(error.message);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          payload: {
            type: "error",
            message: `Request failed: ${error.message}`,
          },
        },
      ]);
    } finally {
      setBusy(false);
    }
  }
  const examples = [
          "How do I reset my password?",
          "What is the leave policy?",
          "How do I claim reimbursement?",
    "Show my Jira tickets",
    "What is the status of SD-123?",
  ];

  if (authLoading) {
    return <div style={{ minHeight: "100vh", display: "grid", placeItems: "center" }}>Loading employee session…</div>;
  }
  if (!employee) {
    return <EmployeeLogin onAuthenticated={(user) => { setEmployee(user); checkHealth(); checkJiraStatus(); }} />;
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Bot size={23} />
          </div>
          <div>
            <strong>SmartDesk AI</strong>
            <span>AI SUPPORT WORKSPACE</span>
          </div>
        </div>
        <div className="jira-connect-card">
          <div className="jira-connect-status">
            {jiraStatus.connected
              ? `Connected: ${jiraStatus.site_name || "Jira"}`
              : "Jira not connected"}
          </div>
          {jiraStatus.connected ? (
            <button
              onClick={async () => {
                await fetch("/api/jira/logout", {
                  method: "POST",
                  credentials: "include",
                });
                checkJiraStatus();
              }}
            >
              Disconnect Jira
            </button>
          ) : (
            <button
              onClick={() => {
                window.location.href = "/api/jira/login";
              }}
            >
              Connect Jira
            </button>
          )}
        </div>
        <div className="sidebar-bottom">
          <div className="health-card">
            <div className="health-heading">
              <span>Backend status</span>
              <button onClick={checkHealth} aria-label="Refresh backend status">
                ↻
              </button>
            </div>
            <div className="health-status">
              {health.ok ? <Wifi size={15} /> : <WifiOff size={15} />}
              <span className={health.ok ? "green" : "red"}>
                {health.detail}
              </span>
            </div>
            {health.count !== undefined && (
              <small>ChromaDB records: {health.count}</small>
            )}
          </div>
          <div className="user-chip">
            <div className="avatar">
              <UserRound size={17} />
            </div>
            <div>
              <strong>{employee.display_name || employee.username}</strong>
              <span>{employee.email}</span>
              <button
                style={{ marginTop: 8 }}
                onClick={async () => {
                  await fetch("/api/auth/logout", { method: "POST", credentials: "include" });
                  setEmployee(null);
                  setMessages([]);
                  setJiraStatus({ connected: false, site_name: null });
                }}
              >Sign out</button>
            </div>
          </div>
        </div>
      </aside>
      <main className="main-panel">
        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-orb">
                <Bot size={31} />
              </div>
              <div className="eyebrow">SMARTDESK AI ASSISTANT</div>
              <div className="example-grid">
                {examples.map((example) => (
                  <button key={example} onClick={() => setInput(example)}>
                    <FileText size={15} />
                    {example}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <div className={`message-row ${message.role}`} key={index}>
                  <div className={`message-avatar ${message.role}`}>
                    {message.role === "user" ? (
                      <UserRound size={17} />
                    ) : (
                      <Bot size={18} />
                    )}
                  </div>
                  <div className="message-body">
                    <div className="message-meta">
                      {message.role === "user" ? "You" : "SmartDesk AI"}{" "}
                      <span>
                        {message.role === "user" ? `· ${message.intent}` : ""}
                      </span>
                    </div>
                    {message.role === "user" ? (
                      <div className="user-bubble">{message.text}</div>
                    ) : (
                      <div className="assistant-bubble">
                        <AssistantContent payload={message.payload} />
                      </div>
                    )}
                  </div>
                </div>
              ))}
              {busy && (
                <div className="typing">
                  <span />
                  <span />
                  <span /> SmartDesk is processing your request…
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </section>
        <footer className="composer-wrap">
          {apiError && (
            <div className="error-banner">
              <CircleAlert size={15} /> {apiError}
            </div>
          )}
          <form className="composer" onSubmit={sendMessage}>
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage(e);
                }
              }}
              placeholder="Type your question or support request…"
              rows={1}
            />
            <button
              type="submit"
              disabled={!input.trim() || busy}
              aria-label="Send message"
            >
              {busy ? <span className="spinner" /> : <Send size={18} />}
            </button>
          </form>
          <div className="composer-foot">
            <span>Enter to send · Shift + Enter for a new line</span>
            <span>
              <ShieldCheck size={13} /> Jira ticket creation requires your
              confirmation
            </span>
          </div>
        </footer>
      </main>
    </div>
  );
}
