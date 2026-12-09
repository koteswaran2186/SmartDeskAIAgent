"""Focused tests for Redis session persistence and HITL ticket state."""
from types import SimpleNamespace
import json
import time
from types import SimpleNamespace
import pytest
from redis.exceptions import RedisError
from backend import session_store as store_module

class FakeLock:
    """ Implement the FakeLock operation used by this module. """
    def __init__(self, acquired=True, release_error=None):
        """ Internal helper that supports the init operation. """
        self.acquired = acquired
        self.release_error = release_error
        self.released = False

    def acquire(self):
        """ Implement the acquire operation used by this module. """
        return self.acquired

    def release(self):
        """ Implement the release operation used by this module. """
        self.released = True
        if self.release_error:
            raise self.release_error


class FakeRedis:
    """ Implement the FakeRedis operation used by this module. """
    def __init__(self):
        """ Internal helper that supports the init operation. """
        self.values = {}
        self.expiries = {}
        self.deleted = []
        self.next_lock = FakeLock()

    def get(self, key):
        """ Read a serialized session/checkpoint value from Redis and safely decode it. """
        return self.values.get(key)

    def set(self, key, value, ex=None, nx=False):
        """ Implement the set operation used by this module. """
        if nx and key in self.values:
            return False
        self.values[key] = value
        self.expiries[key] = ex
        return True

    def expire(self, key, ttl):
        """ Implement the expire operation used by this module. """
        self.expiries[key] = ttl
        return key in self.values

    def delete(self, key):
        """ Delete a session/checkpoint value from Redis. """
        self.deleted.append(key)
        return int(self.values.pop(key, None) is not None)

    def lock(self, *_args, **_kwargs):
        """ Implement the lock operation used by this module. """
        return self.next_lock

    def eval(self, _script, _count, key):
        """ Implement the eval operation used by this module. """
        return self.values.pop(key, None)


def make_store():
    """ Implement the make store operation used by this module. """
    obj = store_module.RedisSessionStore.__new__(store_module.RedisSessionStore)
    obj.prefix = "session:"
    obj.ttl = 300
    obj.jira_state_prefix = "state:"
    obj.jira_session_prefix = "jira:"
    obj.jira_session_ttl = 600
    obj.client = FakeRedis()
    return obj


def test_checkpoint_thread_id_is_stable_and_rejects_empty():
    """ Verify the checkpoint thread id is stable and rejects empty behavior and its expected result. """
    first = store_module.RedisSessionStore.checkpoint_thread_id("chat-1")
    assert first == store_module.RedisSessionStore.checkpoint_thread_id("chat-1")
    assert first.startswith("smartdesk:")
    with pytest.raises(ValueError):
        store_module.RedisSessionStore.checkpoint_thread_id("  ")


def test_get_handles_missing_invalid_and_valid_json():
    """ Verify the get handles missing invalid and valid json behavior and its expected result. """
    store = make_store()
    assert store.get("c1") is None
    store.client.values["session:c1"] = "not-json"
    with pytest.raises(json.JSONDecodeError):
        store.get("c1")
    store.client.values["session:c1"] = json.dumps({"messages": []})
    assert store.get("c1") == {"messages": []}
    assert store.client.expiries["session:c1"] == 300


def test_update_lock_success_timeout_and_release_error():
    """ Verify the update lock success timeout and release error behavior and its expected result. """
    store = make_store()
    result = store.update("c1", lambda current: {**current, "employee": "alice"})
    assert result["employee"] == "alice"
    assert json.loads(store.client.values["session:c1"])["employee"] == "alice"
    store.client.next_lock = FakeLock(acquired=False)
    with pytest.raises(TimeoutError):
        store.update("c1", lambda current: current)
    store.client.next_lock = FakeLock(release_error=RedisError("expired"))
    assert store.update("c1", lambda current: current)["employee"] == "alice"


def test_jira_oauth_state_is_single_use_and_session_ttl_refreshes():
    """ Verify the jira oauth state is single use and session ttl refreshes behavior and its expected result. """
    store = make_store()
    store.set_jira_oauth_state("s1", {"employee": "alice"}, 60)
    assert store.consume_jira_oauth_state("s1") == {"employee": "alice"}
    assert store.consume_jira_oauth_state("s1") is None
    store.set_jira_session("sid", "encrypted")
    assert store.get_jira_session("sid") == "encrypted"
    assert store.client.expiries["jira:sid"] == 600
    store.delete_jira_session("sid")
    assert store.get_jira_session("sid") is None


def test_human_confirmation_pending_and_completed_expiry(monkeypatch):
    """ Verify the human confirmation pending and completed expiry behavior and its expected result. """
    state = {}

    class Memory:
        """ Implement the Memory operation used by this module. """
        def get(self, _cid):
            """ Read a serialized session/checkpoint value from Redis and safely decode it. """
            return dict(state)

        def update(self, _cid, updater):
            """ Write or update a serialized session/checkpoint value in Redis. """
            updated = updater(dict(state))
            state.clear()
            state.update(updated)
            return dict(state)

    monkeypatch.setattr(store_module, "session_store", Memory())

    store_module._set_pending_ticket("c1", {"summary": "VPN"})
    assert store_module._get_pending_ticket("c1")["summary"] == "VPN"

    store_module._set_completed_ticket("c1", {"key": "KAN-1"})
    assert store_module._get_pending_ticket("c1") is None
    
    assert store_module._get_completed_ticket("c1") == {"key": "KAN-1"}
    state["completed_ticket"]["completed_at"] = time.time() - store_module._HITL_COMPLETED_TTL_SECONDS - 1
    assert store_module._get_completed_ticket("c1") is None

def test_pending_ticket_expiry_clears_pending(monkeypatch):
    """ Verify the pending ticket expiry clears pending behavior and its expected result. """
    state = {"pending_ticket": {"summary": "old", "created_at": 1}}

    class Memory:
        """ Implement the Memory operation used by this module. """
        def get(self, _cid):
            """ Read a serialized session/checkpoint value from Redis and safely decode it. """
            return dict(state)

        def update(self, _cid, updater):
            """ Write or update a serialized session/checkpoint value in Redis. """
            updated = updater(dict(state))
            state.clear()
            state.update(updated)
            return dict(state)

    monkeypatch.setattr(store_module, "session_store", Memory())
    assert store_module._get_pending_ticket("c1") is None
    assert "pending_ticket" not in state

def test_session_store_remaining_branches(monkeypatch):
    store = store_module.RedisSessionStore()

    monkeypatch.setattr(
        store,
        "client",
        SimpleNamespace(
            get=lambda _k: json.dumps(
                {"completed_ticket": {"response": {"type": "ticket_created"}, "completed_at": 0}}
            ),
            expire=lambda *_a: True,
        ),
    )
    monkeypatch.setattr(store_module, "session_store", store)
    assert store_module._get_completed_ticket("expired-cid") is None

    with pytest.raises(ValueError):
        store_module.RedisSessionStore.checkpoint_thread_id("   ")

    class _FlakyLock:
        def acquire(self):
            return True

        def release(self):
            raise RedisError("lock expired")

    data: dict[str, str] = {}
    monkeypatch.setattr(
        store,
        "client",
        SimpleNamespace(
            lock=lambda *_a, **_kw: _FlakyLock(),
            get=lambda k: data.get(k),
            set=lambda k, v, ex=None: data.__setitem__(k, v),
        ),
    )
    updated = store.update("cid-1", lambda mem: {**mem, "flag": True})
    assert updated["flag"] is True

    lock_sentinel = object()
    seen = {}
    monkeypatch.setattr(
        store,
        "client",
        SimpleNamespace(
            lock=lambda name, timeout=None, blocking_timeout=None: seen.update(
                {"name": name, "timeout": timeout, "blocking_timeout": blocking_timeout}
            )
            or lock_sentinel
        ),
    )
    assert store.jira_refresh_lock("sess-1") is lock_sentinel
    assert seen["name"].endswith("sess-1:refresh-lock")
    assert time.time() > 0
