"""Redis-backed ShortTermMemory configuration and ordering tests."""

import json
from unittest.mock import patch

import pytest

import mediZJ.memory.short_term as short_term_module
from mediZJ.memory.short_term import ShortTermMemory


class _FakePipeline:
    def __init__(self, client):
        self.client = client
        self.commands = []

    def lpush(self, key, value):
        self.commands.append(("lpush", key, value))
        return self

    def expire(self, key, ttl):
        self.commands.append(("expire", key, ttl))
        return self

    def lrange(self, key, start, end):
        self.commands.append(("lrange", key, start, end))
        return self

    def get(self, key):
        self.commands.append(("get", key))
        return self

    def execute(self):
        results = []
        for command_data in self.commands:
            command = command_data[0]
            key = command_data[1]
            if command == "lpush":
                _, _, value = command_data
                self.client.lpush(key, value)
                results.append(1)
            elif command == "expire":
                results.append(1)
            elif command == "lrange":
                _, _, start, end = command_data
                results.append(self.client.lrange(key, start, end))
            elif command == "get":
                results.append(self.client.get(key))
        return results


class _FakeRedis:
    def __init__(self):
        self.data = {}

    def ping(self):
        return True

    def register_script(self, _script):
        return None

    def pipeline(self):
        return _FakePipeline(self)

    def lpush(self, key, value):
        self.data.setdefault(key, []).insert(0, value)

    def expire(self, _key, _ttl):
        return True

    def llen(self, key):
        return len(self.data.get(key, []))

    def lrange(self, key, start, end):
        values = self.data.get(key, [])
        if end == -1:
            return values[start:]
        return values[start:end + 1]

    def get(self, key):
        return self.data.get(key)


@pytest.fixture(autouse=True)
def reset_singleton():
    ShortTermMemory._instance = None
    yield
    ShortTermMemory._instance = None


def test_environment_selects_redis_and_reads_connection_settings(monkeypatch):
    monkeypatch.setenv("SHORT_TERM_MEMORY_STORAGE", "redis")
    monkeypatch.setenv("SHORT_TERM_MEMORY_TTL", "7200")
    monkeypatch.setenv("REDIS_HOST", "redis")
    monkeypatch.setenv("REDIS_PORT", "6380")
    monkeypatch.setenv("REDIS_DB", "2")
    monkeypatch.setenv("REDIS_PASSWORD", "secret")

    fake_redis = _FakeRedis()
    with patch.object(short_term_module, "ENTROPY_ENABLED", False):
        with patch("redis.Redis", return_value=fake_redis) as redis_factory:
            memory = ShortTermMemory()

    assert memory.storage_type == "redis"
    assert memory.ttl_seconds == 7200
    redis_factory.assert_called_once_with(
        host="redis",
        port=6380,
        db=2,
        password="secret",
        decode_responses=True,
    )


@pytest.mark.asyncio
async def test_redis_restore_preserves_chronological_order(monkeypatch):
    monkeypatch.setenv("SHORT_TERM_MEMORY_STORAGE", "redis")
    fake_redis = _FakeRedis()

    with patch.object(short_term_module, "ENTROPY_ENABLED", False):
        with patch("redis.Redis", return_value=fake_redis):
            memory = ShortTermMemory()

    messages = [
        {"role": "user", "content": "旧消息", "timestamp": "2026-01-01T00:00:00"},
        {"role": "assistant", "content": "新消息", "timestamp": "2026-01-01T00:01:00"},
    ]
    restored = await memory.restore_session("session-1", messages)

    assert restored is True
    restored_messages = await memory.get_recent_messages("session-1", limit=None)
    assert [message["content"] for message in restored_messages] == ["旧消息", "新消息"]

    raw_messages = [json.loads(value) for value in fake_redis.data["wm:session-1"]]
    assert [message["content"] for message in raw_messages] == ["新消息", "旧消息"]
