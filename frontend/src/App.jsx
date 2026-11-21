import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, Bot, CheckCircle2, CircleAlert, Clock3, Database,
  FileText, MessageSquare, Plus, Send, ShieldCheck, Ticket, UserRound, Wifi, WifiOff
} from "lucide-react";

const INTENTS = [
  { value: "knowledge", label: "Knowledge base", hint: "Ask HR / IT / payroll / onboarding questions" },
  { value: "create_ticket", label: "Create ticket", hint: "Prepare a Jira ticket preview" },
  { value: "ticket_status", label: "Ticket status", hint: "Check a Jira key or list your tickets by employee email" },
  { value: "other", label: "Other / clarification", hint: "Test the clarification route" }
];

const newConversationId = () =>
  globalThis.crypto?.randomUUID?.() || `sd-${Date.now()}-${Math.random().toString(16).slice(2)}`;

function readResponse(payload) {
  if (typeof payload === "string") return payload;
  return payload?.answer || payload?.message || payload?.detail ||
    payload?.response?.answer || JSON.stringify(payload, null, 2);
}

function SourceList({ sources }) {
  if (!Array.isArray(sources) || sources.length === 0) return null;
  return (
    <details className="sources">
      <summary>Retrieved knowledge sources ({sources.length})</summary>
      <div className="source-list">
        {sources.map((source, index) => {
          const title = source.source || source.file_name || source.id || `Source ${index + 1}`;
          const excerpt = source.excerpt || source.content || source.text || source.page_content;
          return (
            <div className="source-item" key={`${title}-${index}`}>
              <strong>{title}</strong>
              {excerpt && <p>{String(excerpt).slice(0, 420)}{String(excerpt).length > 420 ? "…" : ""}</p>}
              {(source.hybrid_score !== undefined || source.bm25_score !== undefined) && (
                <small>
                  Hybrid: {Number(source.hybrid_score || 0).toFixed(4)}
                  {source.dense_score !== undefined ? ` · Dense: ${Number(source.dense_score).toFixed(3)}` : ""}
                  {source.bm25_score !== undefined ? ` · BM25: ${Number(source.bm25_score).toFixed(3)}` : ""}
                </small>
              )}
            </div>
          );
        })}
      </div>
    </details>
  );
}

const fmtDate = value => (value ? new Date(value).toLocaleString() : "Not available");

const ui = {
  card: { border: "1px solid rgba(128,128,128,.35)", borderRadius: 10, padding: "12px 14px", marginTop: 10 },
  row: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" },
  muted: { opacity: 0.75 },
  pre: { whiteSpace: "pre-wrap", wordBreak: "break-word", margin: "6px 0 0" },
  grid: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "6px 16px", margin: "10px 0" }
};

function statusColors(category) {
  if (category === "Done") return { background: "rgba(34,160,90,.18)", color: "#22a05a" };
  if (category === "In Progress") return { background: "rgba(50,120,230,.18)", color: "#3a7be0" };
  return { background: "rgba(128,128,128,.22)", color: "inherit" };
}

function StatusBadge({ status, category }) {
  return (
    <span className="ticket-status-badge" style={{ ...statusColors(category), padding: "2px 10px", borderRadius: 999, fontSize: 12, fontWeight: 600 }}>
      {status || "Unknown"}
    </span>
  );
}

function TicketSelection({ tickets, onView }) {
  return (
    <div className="ticket-status-list">
      {tickets.map((ticket, index) => (
        <div className="ticket-status-item" style={ui.card} key={ticket.key || ticket.id}>
          <div style={ui.row}>
            <div><span style={ui.muted}>{index + 1}.</span> <strong>{ticket.key}</strong> <StatusBadge status={ticket.status} category={ticket.status_category} /></div>
            {onView && <button type="button" onClick={() => onView(ticket.key)}>View details</button>}
          </div>
          <p>{ticket.summary || "(No summary)"}</p>
          <small>Priority: {ticket.priority || "Not set"} · Updated: {fmtDate(ticket.updated)}</small>
        </div>
      ))}
    </div>
  );
}

function TicketDetails({ ticket, onRefresh }) {
  const comments = ticket.comments || [];
  return (
    <div className="ticket-details" style={ui.card}>
      <div style={ui.row}>
        <div><strong>{ticket.key}</strong> <StatusBadge status={ticket.status} category={ticket.status_category} /></div>
        <div style={{ display: "flex", gap: 8 }}>
          {onRefresh && <button type="button" onClick={() => onRefresh(ticket.key)}>Refresh status</button>}
          {ticket.url && <a href={ticket.url} target="_blank" rel="noreferrer">Open in Jira</a>}
        </div>
      </div>
      <h4 style={{ margin: "10px 0 0" }}>{ticket.summary || "(No summary)"}</h4>
      <div style={ui.grid}>
        <small><b>Priority:</b> {ticket.priority || "Not set"}</small>
        <small><b>Type:</b> {ticket.issue_type || "Not set"}</small>
        <small><b>Assigned to:</b> {ticket.assignee || "Not assigned yet"}</small>
        <small><b>Created:</b> {fmtDate(ticket.created)}</small>
        <small><b>Last updated:</b> {fmtDate(ticket.updated)}</small>
        {ticket.resolved && <small><b>Resolved:</b> {fmtDate(ticket.resolved)}</small>}
      </div>
      <strong>Description</strong>
      <p style={ui.pre}>{ticket.description || "No description was provided."}</p>
      <div style={{ marginTop: 14 }}><strong>Updates from the support team ({comments.length})</strong></div>
      {ticket.comments_error && <p style={ui.muted}>Comments could not be loaded: {ticket.comments_error}</p>}
      {!ticket.comments_error && comments.length === 0 && <p style={ui.muted}>No comments yet. The support team has not replied.</p>}
      {comments.map(comment => (
        <div key={comment.id} style={{ borderLeft: "3px solid rgba(128,128,128,.45)", paddingLeft: 10, marginTop: 10 }}>
          <div><strong>{comment.author}</strong> <small style={ui.muted}>{comment.from_support ? "Support team" : "You"} · {fmtDate(comment.created)}</small></div>
          <p style={ui.pre}>{comment.body}</p>
        </div>
      ))}
    </div>
  );
}

function AssistantContent({ payload }) {
  const [ticketSummary, setTicketSummary] = useState(payload?.ticket_preview?.summary || "");
  const [ticketDescription, setTicketDescription] = useState(payload?.ticket_preview?.description || "");
  const [employeeId, setEmployeeId] = useState(payload?.ticket_preview?.employee_id || "");
  const [employeeEmail, setEmployeeEmail] = useState(payload?.ticket_preview?.employee_email || "");
  const [priority, setPriority] = useState(payload?.ticket_preview?.priority || "Medium");
  const [labels, setLabels] = useState((payload?.ticket_preview?.labels || []).join(", "));
  const type = payload?.type || "assistant";
  const answer = readResponse(payload);
  const isEscalation = type === "escalation";
  const isPlaceholder = type === "ticket_status_not_enabled";
  return (
    <div className="assistant-content">
      <p className="answer-text">{answer}</p>
      {isEscalation && payload?.message && (
        <p className="answer-text escalation-offer">{payload.message}</p>
      )}
      {payload?.generation_status === "success" && payload?.answer_generated_by && (
        <small className="retrieval-meta">Answer generated by {payload.answer_generated_by} · grounded in retrieved knowledge</small>
      )}
      <SourceList sources={payload?.sources} />
      {payload?.retrieved_count !== undefined && (
        <small className="retrieval-meta">
          Retrieved {payload.retrieved_count} knowledge chunk(s)
          {payload.retrieval_strategy ? ` · ${payload.retrieval_strategy}` : ""}
        </small>
      )}
      {payload?.type === "ticket_confirmation" && payload?.ticket_preview && (
        <div className="ticket-preview">
          <strong>Ticket preview — please review</strong>
          <label className="ticket-description-label">Issue summary</label>
          <input className="ticket-description-edit" value={ticketSummary} onChange={e => setTicketSummary(e.target.value)} />
          <label className="ticket-description-label">Issue description</label>
          <textarea className="ticket-description-edit" value={ticketDescription} onChange={e => setTicketDescription(e.target.value)} rows={5} />
          <label className="ticket-description-label">Employee ID *</label>
          <input className="ticket-description-edit" value={employeeId} onChange={e => setEmployeeId(e.target.value)} placeholder="Enter your employee ID" required />
          <label className="ticket-description-label">Employee Email *</label>
          <input className="ticket-description-edit" type="email" value={employeeEmail} onChange={e => setEmployeeEmail(e.target.value)} placeholder="Enter your employee email" required />
          <label className="ticket-description-label">Priority</label>
          <select className="ticket-description-edit" value={priority} onChange={e => setPriority(e.target.value)}>
            {['Lowest','Low','Medium','High','Highest'].map(x => <option key={x}>{x}</option>)}
          </select>
          <label className="ticket-description-label">Labels (comma-separated)</label>
          <input className="ticket-description-edit" value={labels} onChange={e => setLabels(e.target.value)} placeholder="IT-Support, Payroll" />
          <p><b>Category:</b> {payload.ticket_preview.category}</p>
          <div className="ticket-actions">
            <button type="button" onClick={() => payload.onConfirm?.({summary:ticketSummary, description:ticketDescription, employee_id:employeeId, employee_email:employeeEmail, priority, labels:labels.split(",").map(x=>x.trim()).filter(Boolean)})}>Confirm and create Jira ticket</button>
            <button type="button" className="cancel-ticket" onClick={() => payload.onCancel?.()}>Cancel</button>
          </div>
          <small>No Jira issue is created until you select Confirm.</small>
        </div>
      )}
      {payload?.type === "ticket_created" && payload?.ticket && (
        <div className="ticket-created-result">
          <strong>Jira ticket created successfully</strong>
          <p>Ticket ID: {payload.ticket.id}</p>
          <p>Ticket key: {payload.ticket.key}</p>
        </div>
      )}
      {payload?.type === "ticket_status" && (
        <div className="ticket-status-results">
          <strong>Jira ticket status</strong>
          <p>{payload.message}</p>
          {Array.isArray(payload.tickets) && payload.tickets.length > 0 && (
            <div className="ticket-status-list">
              {payload.tickets.map(ticket => (
                <div className="ticket-status-item" key={ticket.key || ticket.id}>
                  <div><strong>{ticket.key}</strong> <span className="ticket-status-badge">{ticket.status}</span></div>
                  <p>{ticket.summary || "(No summary)"}</p>
                  <small>Priority: {ticket.priority || "Not set"} · Updated: {ticket.updated ? new Date(ticket.updated).toLocaleString() : "Not available"}</small>
                  {ticket.url && <a href={ticket.url} target="_blank" rel="noreferrer">Open in Jira</a>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
      {payload?.type === "ticket_status_error" && <div className="notice"><Activity size={16} /> {payload.message}</div>}
      {payload?.type === "request_email" && <div className="notice">{payload.message}</div>}
    </div>
  );
}

export default function App() {
  const [jiraStatus, setJiraStatus] = useState({connected:false, site_name:null});
  const [input, setInput] = useState("");
  const [intent, setIntent] = useState("knowledge");
  const [conversationId, setConversationId] = useState(newConversationId);
  const [messages, setMessages] = useState([]);
  const [busy, setBusy] = useState(false);
  const [health, setHealth] = useState({ loading: true, ok: false, detail: "Checking backend…" });
  const [apiError, setApiError] = useState("");
  const bottomRef = useRef(null);

  const selectedIntent = useMemo(
    () => INTENTS.find(x => x.value === intent),
    [intent]
  );
  
  async function checkHealth() {
    setHealth({ loading: true, ok: false, detail: "Checking backend…" });
    try {
      const response = await fetch("/api/health");
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || `HTTP ${response.status}`);
      setHealth({
        loading: false,
        ok: data.status === "ok",
        detail: data.status === "ok" ? "FastAPI connected" : "Backend unavailable",
        count: data.knowledge_collection_count
      });
    } catch (error) {
      setHealth({ loading: false, ok: false, detail: error.message });
    }
  }

  async function checkJiraStatus() {
    try { const r = await fetch("/api/jira/status", {credentials:"include"}); const d = await r.json(); setJiraStatus(d); }
    catch { setJiraStatus({connected:false}); }
  }
  useEffect(() => { checkHealth(); checkJiraStatus(); }, []);
  useEffect(() => { if (new URLSearchParams(window.location.search).get("jira") === "connected") { checkJiraStatus(); window.history.replaceState({}, "", window.location.pathname); } }, []);
  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages, busy]);

  async function sendMessage(event) {
    event?.preventDefault();
    const message = input.trim();
    if (!message || busy) return;

    const userMessage = { role: "user", text: message, intent };
    setMessages(prev => [...prev, userMessage]);
    setInput("");
    setBusy(true);
    setApiError("");

    await callChat({ message, intent, confirm_ticket: null });
  }

  async function callChat({ message, intent: requestIntent = "knowledge", confirm_ticket = null, ticket_description_override = null, ticket_fields = null, replaceTicketReview = false }) {
    setBusy(true);
    setApiError("");
    try {
      const response = await fetch("/api/chat", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId, message, intent: requestIntent,
          confirm_ticket, ticket_description_override, ticket_fields })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || `Request failed (${response.status})`);
      const payload = { ...data };
      if (data.type === "ticket_confirmation") {
        payload.onConfirm = (fields) => callChat({ message: "Confirm Jira ticket creation", confirm_ticket: true, ticket_fields: fields, replaceTicketReview: true });
        payload.onCancel = () => callChat({ message: "Cancel Jira ticket creation", confirm_ticket: false, replaceTicketReview: true });
      }
      if (data.type === "ticket_created") {
        payload.onCheckStatus = (key) => callChat({ message: `Check Jira ticket status for ${key}`, intent: "ticket_status" });
      }
      setMessages(prev => {
        const createdMessage = { role: "assistant", payload };
        if (replaceTicketReview && ["ticket_created", "ticket_cancelled"].includes(data.type)) {
          const next = [...prev];
          const reviewIndex = next.findLastIndex(item => item.role === "assistant" && item.payload?.type === "ticket_confirmation");
          if (reviewIndex >= 0) next[reviewIndex] = createdMessage;
          else next.push(createdMessage);
          return next;
        }
        return [...prev, createdMessage];
      });
    } catch (error) {
      setApiError(error.message);
      setMessages(prev => [...prev, { role: "assistant", payload: { type: "error", message: `Request failed: ${error.message}` } }]);
    } finally { setBusy(false); }
    }


  function startNewChat() {
    setConversationId(newConversationId());
    setMessages([]);
    setInput("");
    setApiError("");
  }

  const examples = intent === "knowledge"
    ? ["How do I reset my password?", "What is the leave policy?", "How do I claim reimbursement?"]
    : intent === "create_ticket"
      ? ["My laptop is not starting", "VPN is not connecting"]
      : intent === "ticket_status"
        ? ["Show my open tickets", "What is the status of my support request?"]
        : ["Hello", "I need help"];
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Bot size={23} /></div>
          <div><strong>SmartDesk AI</strong><span>AI SUPPORT WORKSPACE</span></div>
        </div>
        <div className="jira-connect-card">
          <div className="jira-connect-status">{jiraStatus.connected ? `Connected: ${jiraStatus.site_name || "Jira"}` : "Jira not connected"}</div>
          {jiraStatus.connected ? <button onClick={async()=>{await fetch("/api/jira/logout",{method:"POST",credentials:"include"});checkJiraStatus();}}>Disconnect Jira</button> : <button onClick={()=>{window.location.href="/api/jira/login";}}>Connect Jira</button>}
        </div>
        <div className="sidebar-bottom">
          <div className="health-card">
            <div className="health-heading"><span>Backend status</span><button onClick={checkHealth} aria-label="Refresh backend status">↻</button></div>
            <div className="health-status">
              {health.ok ? <Wifi size={15} /> : <WifiOff size={15} />}
              <span className={health.ok ? "green" : "red"}>{health.detail}</span>
            </div>
            {health.count !== undefined && <small>ChromaDB records: {health.count}</small>}
          </div>
          <div className="user-chip"><div className="avatar"><UserRound size={17} /></div><div><strong>Demo user</strong><span>SmartDesk tester</span></div></div>
        </div>
      </aside>
      <main className="main-panel">
        <section className="chat-area">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-orb"><Bot size={31} /></div>
              <div className="eyebrow">SMARTDESK AI ASSISTANT</div>
              <div className="example-grid">
                {examples.map(example => <button key={example} onClick={() => setInput(example)}><FileText size={15} />{example}</button>)}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message, index) => (
                <div className={`message-row ${message.role}`} key={index}>
                  <div className={`message-avatar ${message.role}`}>
                    {message.role === "user" ? <UserRound size={17} /> : <Bot size={18} />}
                  </div>
                  <div className="message-body">
                    <div className="message-meta">{message.role === "user" ? "You" : "SmartDesk AI"} <span>{message.role === "user" ? `· ${message.intent}` : ""}</span></div>
                    {message.role === "user" ? <div className="user-bubble">{message.text}</div> : <div className="assistant-bubble"><AssistantContent payload={message.payload} /></div>}
                  </div>
                </div>
              ))}
              {busy && <div className="typing"><span /><span /><span /> SmartDesk is processing your request…</div>}
              <div ref={bottomRef} />
            </div>
          )}
        </section>
        <footer className="composer-wrap">
          {apiError && <div className="error-banner"><CircleAlert size={15} /> {apiError}</div>}
          <form className="composer" onSubmit={sendMessage}>
            <textarea value={input} onChange={e => setInput(e.target.value)} onKeyDown={e => {
              if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(e); }
            }} placeholder="Type your question or support request…" rows={1} />
            <button type="submit" disabled={!input.trim() || busy} aria-label="Send message">{busy ? <span className="spinner" /> : <Send size={18} />}</button>
          </form>
          <div className="composer-foot"><span>Enter to send · Shift + Enter for a new line</span><span><ShieldCheck size={13} /> Jira ticket creation requires your confirmation</span></div>
        </footer>
      </main>
    </div>
  );
}