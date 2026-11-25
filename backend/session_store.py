"""Redis-backed conversation session store for SmartDesk."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any

import redis
from redis.exceptions import RedisError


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
