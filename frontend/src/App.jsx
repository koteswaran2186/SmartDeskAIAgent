import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, Bot, CheckCircle2, CircleAlert, Clock3, Database,
  FileText, MessageSquare, Plus, Send, ShieldCheck, Ticket, UserRound, Wifi, WifiOff
} from "lucide-react";

const INTENTS = [
  { value: "knowledge", label: "Knowledge base", hint: "Ask HR / IT / payroll / onboarding questions" },
  { value: "create_ticket", label: "Create ticket", hint: "Phase 1 route placeholder – does not create Jira tickets" },
  { value: "ticket_status", label: "Ticket status", hint: "Phase 1 route placeholder – does not query Jira" },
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
      <summary><Database size={14} /> Retrieved knowledge sources ({sources.length})</summary>
      <div className="source-list">
        {sources.map((source, index) => {
          const title = source.source || source.file_name || source.id || `Source ${index + 1}`;
          const excerpt = source.excerpt || source.content || source.text || source.page_content;
          return (
            <div className="source-item" key={`${title}-${index}`}>
              <strong>{title}</strong>
              {excerpt && <p>{String(excerpt).slice(0, 420)}{String(excerpt).length > 420 ? "…" : ""}</p>}
              {source.score !== undefined && <small>Score: {Number(source.score).toFixed(3)}</small>}
            </div>
          );
        })}
      </div>
    </details>
  );
}

function AssistantContent({ payload }) {
  const type = payload?.type || "assistant";
  const answer = readResponse(payload);
  const isEscalation = type === "escalation";
  const isPlaceholder = type === "create_ticket_pending" || type === "ticket_status_pending";
  return (
    <div className="assistant-content">
      <div className={`answer-label ${isEscalation ? "warning" : isPlaceholder ? "muted" : ""}`}>
        {isEscalation ? <CircleAlert size={15} /> : isPlaceholder ? <Clock3 size={15} /> : <ShieldCheck size={15} />}
        {isEscalation ? "Knowledge not sufficient" : isPlaceholder ? "Phase 1 route check" : "SmartDesk response"}
      </div>
      <p className="answer-text">{answer}</p>
      {payload?.requires_confirmation && (
        <div className="notice"><CircleAlert size={16} /> Escalation offer only. Jira ticket creation is not connected in Phase 1.</div>
      )}
      {isPlaceholder && (
        <div className="notice"><Activity size={16} /> This confirms LangGraph reached the selected branch. No Jira API operation was performed.</div>
      )}
      <SourceList sources={payload?.sources} />
      {payload?.retrieved_count !== undefined && (
        <div className="retrieval-meta"><Database size={13} /> Retrieved document count: {payload.retrieved_count}</div>
      )}
    </div>
  );
}

export default function App() {
  const [email, setEmail] = useState("");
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

  useEffect(() => { checkHealth(); }, []);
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

    const requestBody = {
      conversation_id: conversationId,
      message,
      intent,
      ...(email.trim() ? { employee_email: email.trim() } : {})
    };

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || `Request failed (${response.status})`);
      setMessages(prev => [...prev, { role: "assistant", payload: data }]);
    } catch (error) {
      setApiError(error.message);
      setMessages(prev => [...prev, {
        role: "assistant",
        payload: { type: "error", message: `Request failed: ${error.message}` }
      }]);
    } finally {
      setBusy(false);
    }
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
          <div className="composer-foot"><span>Enter to send · Shift + Enter for a new line</span><span><ShieldCheck size={13} /> Phase 1: Jira actions are placeholders</span></div>
        </footer>
      </main>
    </div>
  );
}