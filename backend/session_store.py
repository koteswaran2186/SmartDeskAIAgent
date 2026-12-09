"""Redis-backed conversation session store for SmartDesk."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import redis
from dotenv import load_dotenv
from redis.exceptions import RedisError
from backend.config import get_logger

logger = get_logger("session_store")
# Load project-root settings before constructing the Redis client. main.py imports
# jira_auth before config.py, so this module must not rely on config import order.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

_HITL_PENDING_TTL_SECONDS = int(os.getenv("SMARTDESK_HITL_PENDING_TTL_SECONDS", "1800"))
_HITL_COMPLETED_TTL_SECONDS = int(os.getenv("SMARTDESK_HITL_COMPLETED_TTL_SECONDS", "3600"))

def _get_pending_ticket(conversation_id: str) -> dict[str, Any] | None:
    """ Internal helper that supports the get pending ticket operation. """
    logger.info("Inside of _get_pending_ticket")
    memory = session_store.get(conversation_id) or {}
    pending = memory.get("pending_ticket")
    if not isinstance(pending, dict):
        return None
    if time.time() - float(pending.get("created_at", 0)) > _HITL_PENDING_TTL_SECONDS:
        _clear_pending_ticket(conversation_id)
        return None
    return pending


def _set_pending_ticket(conversation_id: str, pending: dict[str, Any]) -> None:
    """ Internal helper that supports the set pending ticket operation. """
    logger.info("Inside of _set_pending_ticket")
    pending_record = {**pending, "created_at": time.time()}

    def update(memory: dict[str, Any]) -> dict[str, Any]:
        """ Write or update a serialized session/checkpoint value in Redis. """
        memory.pop("completed_ticket", None)
        memory["pending_ticket"] = pending_record
        return memory

    session_store.update(conversation_id, update)


def _clear_pending_ticket(conversation_id: str) -> None:
    """ Internal helper that supports the clear pending ticket operation. """
    logger.info("Inside of _clear_pending_ticket")
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        """Atomically clear transient ticket/escalation state, preserving chat and auth."""
        for key in (
            "pending_ticket",
            "pending_escalation",
            "completed_ticket",
            "duplicate_ticket",
            "ticket_key",
            "ticket_result",
            "jira_result",
            "ticket_creation_result",
            "last_ticket_key",
        ):
            memory.pop(key, None)
        return memory

    session_store.update(conversation_id, update)


def _get_completed_ticket(conversation_id: str) -> dict[str, Any] | None:
    """ Internal helper that supports the get completed ticket operation. """
    logger.info("Inside of _get_completed_ticket")
    memory = session_store.get(conversation_id) or {}
    completed = memory.get("completed_ticket")
    if not isinstance(completed, dict):
        return None
    if time.time() - float(completed.get("completed_at", 0)) > _HITL_COMPLETED_TTL_SECONDS:
        return None
    return completed.get("response")


def _set_completed_ticket(conversation_id: str, response: dict[str, Any]) -> None:
    """ Internal helper that supports the set completed ticket operation. """
    logger.info("Inside of _set_completed_ticket")
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        """ Write or update a serialized session/checkpoint value in Redis. """
        memory.pop("pending_ticket", None)
        memory["completed_ticket"] = {"response": response, "completed_at": time.time()}
        return memory

    session_store.update(conversation_id, update)

class RedisSessionStore:
    """Shared Redis client for conversation memory and Jira authentication."""

    def __init__(self) -> None:
        """ Internal helper that supports the init operation. """
        logger.info("Initializing RedisSessionStore")
        self.url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.prefix = os.getenv("REDIS_KEY_PREFIX", "smartdesk:session:")
        self.ttl = int(os.getenv("SMARTDESK_SESSION_TTL_SECONDS", "86400"))
        self.jira_state_prefix = os.getenv(
            "JIRA_OAUTH_STATE_KEY_PREFIX", "smartdesk:jira:oauth_state:"
        )
        self.jira_session_prefix = os.getenv(
            "JIRA_AUTH_SESSION_KEY_PREFIX", "smartdesk:jira:session:"
        )
        self.jira_session_ttl = int(
            os.getenv("JIRA_AUTH_SESSION_TTL_SECONDS", str(30 * 24 * 60 * 60))
        )
        self.client: redis.Redis = redis.Redis.from_url(
            self.url,
            decode_responses=True,
            socket_connect_timeout=float(os.getenv("REDIS_CONNECT_TIMEOUT", "3")),
            socket_timeout=float(os.getenv("REDIS_SOCKET_TIMEOUT", "3")),
            health_check_interval=30,
        )

    def ping(self) -> bool:
        """ Check whether the Redis session-store connection is available. """
        return bool(self.client.ping())

    @staticmethod
    def checkpoint_thread_id(conversation_id: str) -> str:
        """Return a stable, non-identifying LangGraph thread ID for this conversation."""
        logger.info("Inside of checkpoint_thread_id")
        value = (conversation_id or "").strip()
        if not value:
            raise ValueError("A conversation ID is required for LangGraph checkpointing.")
        return "smartdesk:" + hashlib.sha256(value.encode("utf-8")).hexdigest()

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        """ Read a serialized session/checkpoint value from Redis and safely decode it. """
        logger.info("Inside of RedisSessionStore.get")
        key = self.prefix + conversation_id
        raw = self.client.get(key)
        if not isinstance(raw, (str, bytes, bytearray)):
            return None
        value = json.loads(raw)
        self.client.expire(key, self.ttl)
        return value

    def update(
        self, conversation_id: str, updater: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any]:
        """ Write or update a serialized session/checkpoint value in Redis. """
        logger.info("Inside of RedisSessionStore.update")
        key = self.prefix + conversation_id
        lock = self.client.lock(key + ":lock", timeout=10, blocking_timeout=5)
        if not lock.acquire():
            raise TimeoutError("Could not acquire Redis conversation lock.")
        try:
            raw = self.client.get(key)
            current = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else {}
            updated = updater(current) or current
            updated["updated_at"] = time.time()
            self.client.set(key, json.dumps(updated, ensure_ascii=False), ex=self.ttl)
            return updated
        finally:
            try:
                lock.release()
            except RedisError:
                pass

    def delete(self, conversation_id: str) -> None:
        """ Delete a session/checkpoint value from Redis. """
        logger.info("Inside of RedisSessionStore.delete")
        self.client.delete(self.prefix + conversation_id)

    # ---- Jira OAuth state (single-use) ----
    def set_jira_oauth_state(self, state: str, value: dict[str, Any], ttl: int) -> None:
        """ Persist a short-lived Jira OAuth state value for callback verification. """
        logger.info("Inside of RedisSessionStore.set_jira_oauth_state")
        self.client.set(
            self.jira_state_prefix + state,
            json.dumps(value, separators=(",", ":")),
            ex=ttl,
            nx=True,
        )

    def consume_jira_oauth_state(self, state: str) -> dict[str, Any] | None:
        """ Read and consume the saved OAuth state so it cannot be reused. """
        logger.info("Inside of RedisSessionStore.consume_jira_oauth_state")
        """Atomically get and delete OAuth state so it cannot be replayed."""
        key = self.jira_state_prefix + state
        script = "local v = redis.call('GET', KEYS[1]); if v then redis.call('DEL', KEYS[1]); end; return v"
        raw = cast(str | None, self.client.eval(script, 1, key))
        return json.loads(raw) if raw else None

    # ---- Jira OAuth sessions ----
    def set_jira_session(
        self, session_id: str, encrypted_value: str, ttl: int | None = None
    ) -> None:
        """ Persist an encrypted Jira OAuth session for an employee. """
        logger.info("Inside of RedisSessionStore.set_jira_session")
        self.client.set(
            self.jira_session_prefix + session_id,
            encrypted_value,
            ex=ttl or self.jira_session_ttl,
        )

    def get_jira_session(self, session_id: str) -> str | None:
        """ Retrieve and decrypt the saved Jira OAuth session for an employee. """
        logger.info("Inside of RedisSessionStore.get_jira_session")
        key = self.jira_session_prefix + session_id
        value = cast(str | None, self.client.get(key))
        if value:
            self.client.expire(key, self.jira_session_ttl)
        return value

    def delete_jira_session(self, session_id: str) -> None:
        """ Remove the saved Jira OAuth session for an employee. """
        logger.info("Inside of RedisSessionStore.delete_jira_session")
        self.client.delete(self.jira_session_prefix + session_id)

    def jira_refresh_lock(self, session_id: str):
        """ Acquire a Redis lock to prevent concurrent refreshes of the same Jira token. """
        logger.info("Inside of RedisSessionStore.jira_refresh_lock")
        return self.client.lock(
            f"{self.jira_session_prefix}{session_id}:refresh-lock",
            timeout=45,
            blocking_timeout=12,
        )

session_store = RedisSessionStore()
