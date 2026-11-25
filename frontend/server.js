import express from "express";

const app = express();
const PORT = Number(process.env.PORT || 3000);
const BACKEND_URL = (
  process.env.BACKEND_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

app.use(express.json({ limit: "1mb" }));

app.get("/api/health", async (_req, res) => {
  try {
    const response = await fetch(`${BACKEND_URL}/health`);
    const body = await response.text();
    res.status(response.status).type("application/json").send(body);
  } catch (error) {
    res.status(503).json({
      status: "unavailable",
      message: "Cannot connect to the FastAPI backend.",
      detail: error.message,
    });
  }
});

app.get("/api/jira/login", async (_req, res) => {
  try {
    const upstream = await fetch(`${BACKEND_URL}/api/jira/login`, {
      redirect: "manual",
    });
    const cookie = upstream.headers.get("set-cookie");
    const location = upstream.headers.get("location");
    if (cookie) res.setHeader("set-cookie", cookie);
    if (location) return res.redirect(302, location);
    res.status(upstream.status).send(await upstream.text());
  } catch (error) {
    res.status(502).json({ detail: error.message });
  }
});

app.get("/api/jira/status", async (_req, res) => {
  try {
    const upstream = await fetch(`${BACKEND_URL}/api/jira/status`, {
      headers: { cookie: _req.headers.cookie || "" },
    });
    res
      .status(upstream.status)
      .type("application/json")
      .send(await upstream.text());
  } catch (error) {
    res.status(502).json({ detail: error.message });
  }
});

app.post("/api/jira/logout", async (_req, res) => {
  try {
    const upstream = await fetch(`${BACKEND_URL}/api/jira/logout`, {
      method: "POST",
      headers: { cookie: _req.headers.cookie || "" },
    });
    res
      .status(upstream.status)
      .type("application/json")
      .send(await upstream.text());
  } catch (error) {
    res.status(502).json({ detail: error.message });
  }
});

app.post("/api/chat", async (req, res) => {
  try {
    const response = await fetch(`${BACKEND_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        cookie: req.headers.cookie || "",
      },
      body: JSON.stringify(req.body),
    });
    const contentType =
      response.headers.get("content-type") || "application/json";
    const body = await response.text();
    res.status(response.status).type(contentType).send(body);
  } catch (error) {
    res.status(502).json({
      type: "proxy_error",
      message: "Unable to reach the SmartDesk FastAPI service.",
      detail: error.message,
    });
  }
});

app.listen(PORT, () => {
  console.log(`SmartDesk Node API proxy listening on http://localhost:${PORT}`);
  console.log(`FastAPI backend: ${BACKEND_URL}`);
});
