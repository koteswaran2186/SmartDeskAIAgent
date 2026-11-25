"""Redis-backed conversation session store for SmartDesk."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

import redis
from redis.exceptions import RedisError

_HITL_PENDING_TTL_SECONDS = int(os.getenv("SMARTDESK_HITL_PENDING_TTL_SECONDS", "1800"))  # 30 mins
_HITL_COMPLETED_TTL_SECONDS = int(
    os.getenv("SMARTDESK_HITL_COMPLETED_TTL_SECONDS", "3600")
)  # 1 hour


def _get_pending_ticket(conversation_id: str) -> dict[str, Any] | None:
    memory = session_store.get(conversation_id) or {}
    pending = memory.get("pending_ticket")
    if not isinstance(pending, dict):
        return None
    if time.time() - float(pending.get("created_at", 0)) > _HITL_PENDING_TTL_SECONDS:
        _clear_pending_ticket(conversation_id)
        return None
    return pending


def _set_pending_ticket(conversation_id: str, pending: dict[str, Any]) -> None:
    pending_record = {**pending, "created_at": time.time()}

    def update(memory: dict[str, Any]) -> dict[str, Any]:
        memory.pop("completed_ticket", None)
        memory["pending_ticket"] = pending_record
        return memory

    session_store.update(conversation_id, update)


def _clear_pending_ticket(conversation_id: str) -> None:
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        memory.pop("pending_ticket", None)
        return memory

    session_store.update(conversation_id, update)


def _get_completed_ticket(conversation_id: str) -> dict[str, Any] | None:
    memory = session_store.get(conversation_id) or {}
    completed = memory.get("completed_ticket")
    if not isinstance(completed, dict):
        return None
    if time.time() - float(completed.get("completed_at", 0)) > _HITL_COMPLETED_TTL_SECONDS:
        return None
    return completed.get("response")


def _set_completed_ticket(conversation_id: str, response: dict[str, Any]) -> None:
    def update(memory: dict[str, Any]) -> dict[str, Any]:
        memory.pop("pending_ticket", None)
        memory["completed_ticket"] = {"response": response, "completed_at": time.time()}
        return memory

    session_store.update(conversation_id, update)


class RedisSessionStore:
    def __init__(self) -> None:
        self.url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.prefix = os.getenv("REDIS_KEY_PREFIX", "smartdesk:session:")
        self.ttl = int(os.getenv("SMARTDESK_SESSION_TTL_SECONDS", "86400"))
        self.client = redis.Redis.from_url(
            self.url,
            decode_responses=True,
            socket_connect_timeout=float(os.getenv("REDIS_CONNECT_TIMEOUT", "3")),
            socket_timeout=float(os.getenv("REDIS_SOCKET_TIMEOUT", "3")),
            health_check_interval=30,
        )

    def ping(self) -> bool:
        return bool(self.client.ping())

    def get(self, conversation_id: str) -> dict[str, Any] | None:
        key = self.prefix + conversation_id
        raw = self.client.get(key)
        if not isinstance(raw, (str, bytes, bytearray)):
            return None  # or {}
        value = json.loads(raw)
        # value = json.loads(raw)
        self.client.expire(key, self.ttl)
        return value

    def update(
        self, conversation_id: str, updater: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> dict[str, Any]:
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
        self.client.delete(self.prefix + conversation_id)


session_store = RedisSessionStore()
