"""
Configuration: Logger, API clients, and settings.

This module is imported by everything else, so it must have zero
dependencies on other project modules.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

# ── Load project-root .env ────────────────────────────────────
# config.py is in backend/; the shared .env is in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE, override=False)
# LangSmith tracing is opt-in. Keep trace payloads hidden by default because
# SmartDesk handles employee emails, ticket descriptions and Jira session data.
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "").strip()
if LANGSMITH_TRACING and not LANGSMITH_API_KEY:
    # Do not prevent the application from starting when tracing is misconfigured.
    print(
        "WARNING: LANGSMITH_TRACING is enabled but LANGSMITH_API_KEY is missing; tracing disabled."
    )
    LANGSMITH_TRACING = False
    os.environ["LANGSMITH_TRACING"] = "false"
else:
    os.environ["LANGSMITH_TRACING"] = "true" if LANGSMITH_TRACING else "false"

# The SmartDesk root trace uses explicit allowlists in backend/tracing.py.
# Nested LangChain/LangGraph tracing is disabled inside the root workflow so
# raw prompts, retrieved KB context, employee data and Jira payloads are not sent.
os.environ["LANGSMITH_HIDE_INPUTS"] = os.getenv("LANGSMITH_HIDE_INPUTS", "false")
os.environ["LANGSMITH_HIDE_OUTPUTS"] = os.getenv("LANGSMITH_HIDE_OUTPUTS", "false")
os.environ.setdefault("LANGSMITH_PROJECT", "")


# ── Logger ───────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """Create a module-level logger with a readable format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
            )
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger

logger = get_logger("config")

# ── Validate API key ────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to the project-root .env file.")

LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "").strip()
if LANGSMITH_PROJECT:
    os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT

# ── Clients ──────────────────────────────────────────────────
openai_client = OpenAI(api_key=OPENAI_API_KEY)
llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

logger.info("OpenAI clients initialised  (model: gpt-4o, embeddings: text-embedding-3-small)")