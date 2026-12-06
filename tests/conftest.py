"""Shared test configuration; all external services are mocked by default."""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("SMARTDESK_MODERATION_ENABLED", "false")
os.environ.setdefault("SMARTDESK_INJECTION_GUARD_ENABLED", "false")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/15")
