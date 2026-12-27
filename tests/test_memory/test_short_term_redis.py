"""Redis-backed ShortTermMemory configuration and ordering tests."""

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from uuid import UUID

import numpy as np
import pytest
from loguru import logger

import mediZJ.memory.short_term as short_term_module
from mediZJ.memory.redis_scripts import _WRITE_LUA
from mediZJ.memory.short_term import ShortTermMemory
from mediZJ.trace.context import _current_trace_id, get_current_trace_id


class _FakePipeline:
    def __init__(self, client):
        self.client = client
        self.commands = []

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
            if command == "lrange":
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

    def exists(self, key):
        return key in self.data

    def register_script(self, script):
        if script == _WRITE_LUA:
            return self.write
        return Mock()

    def write(self, keys, args):
        _, mode, *messages = args
        if mode == "restore" and self.data.get(keys[0]):
            return 0
        for value in messages:
            self.lpush(keys[0], value)
        return 1

    def pipeline(self, *, transaction):
        assert transaction is True
        return _FakePipeline(self)

    def lpush(self, key, value):
        self.data.setdefault(key, []).insert(0, value)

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
        socket_connect_timeout=5,
        socket_timeout=5,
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
    assert not await memory.restore_session("session-1", messages)
    restored_messages = await memory.get_recent_messages("session-1", limit=None)
    assert [message["content"] for message in restored_messages] == ["旧消息", "新消息"]

    raw_messages = [json.loads(value) for value in fake_redis.data["wm:session-1"]]
    assert [message["content"] for message in raw_messages] == ["新消息", "旧消息"]


def _raw_history(count: int, length: int = 1) -> list[str]:
    return [
        json.dumps({"role": "user" if i % 2 else "assistant", "content": str(i % 10) * length})
        for i in reversed(range(count))
    ]


@pytest.fixture
async def memory(monkeypatch):
    client = MagicMock()
    client.set.return_value = True
    client.exists.return_value = 0
    client.get.side_effect = lambda key: next(
        c.args[1] for c in reversed(client.set.call_args_list) if c.args[0] == key
    )
    client.pipeline.side_effect = lambda **kwargs: _FakePipeline(client)
    client.lrange.return_value = _raw_history(21)
    client.register_script.side_effect = lambda script: Mock(return_value=1)
    embedding = Mock()
    embedding.encode.side_effect = lambda texts, **kw: np.eye(len(texts))
    monkeypatch.setattr(short_term_module, "load_embedding_model", lambda: embedding)
    monkeypatch.setenv("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "30000")
    monkeypatch.setenv("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "10000")
    monkeypatch.setenv("SHORT_TERM_COMPRESS_TIMEOUT_SECONDS", "120")
    with patch("redis.Redis", return_value=client):
        # 首次历史查询可能先构造无 LLM 的单例，协调器随后才传入客户端。
        instance = ShortTermMemory(storage_type="redis", ttl_seconds=600)
        llm = Mock(chat=AsyncMock(return_value="测试摘要"))
        assert ShortTermMemory(llm_client=llm) is instance
        assert instance.entropy_manager.llm_client is llm
    instance._compress_script.return_value = b"SUCCESS"
    yield instance
    await instance.shutdown()
    assert not instance._compressing
    assert not instance._compression_tasks
    assert not any(
        t.get_coro().__qualname__.endswith("._watch_redis_lock") for t in asyncio.all_tasks()
    )


@pytest.mark.parametrize("name,value", [
    ("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "0"),
    ("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "10000"),
    ("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "-1"),
    ("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "bad"),
    ("SHORT_TERM_COMPRESS_TIMEOUT_SECONDS", "0"),
])
def test_invalid_lease_configuration(monkeypatch, name, value):
    monkeypatch.setenv("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "30000")
    monkeypatch.setenv("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "10000")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        ShortTermMemory(storage_type="redis")


@pytest.mark.parametrize("count,length,identical,compress", [
    (0, 1, False, False),
    (20, 500, False, False),
    (21, 1, False, True),
    (1, 501, False, True),
    (2, 1, True, True),
])
async def test_trigger_boundaries_and_unlock(memory, count, length, identical, compress):
    client = memory.redis_client
    client.lrange.return_value = _raw_history(count, length)
    if identical:
        memory.entropy_manager.embedding_client.encode.side_effect = lambda *a, **kw: np.ones((2, 1))
    await memory._maybe_compress_incremental_redis("s")
    client.lrange.assert_called_once_with("wm:s", 5, -1)
    assert not memory._compressing
    chat = memory.entropy_manager.llm_client.chat
    if compress:
        chat.assert_awaited_once()
        args = memory._compress_script.call_args.kwargs["args"]
        assert args[1:4] == [count, 5, 600]
        assert json.loads(args[4]) == {"role": "assistant", "content": "[语义摘要] 测试摘要"}
        if identical:
            memory.entropy_manager.embedding_client.encode.assert_called_once()
        memory._release_script.assert_not_called()
    else:
        chat.assert_not_awaited()
        memory._compress_script.assert_not_called()
        memory._release_script.assert_called_once_with(
            keys=["compress_lock:s"], args=[client.set.call_args.args[1]]
        )


async def test_nonblocking_lease_conflict_before_expensive_work(memory):
    client = memory.redis_client
    client.set.return_value = None
    for _ in range(2):
        await memory._maybe_compress_incremental_redis("s")
    assert client.set.call_count == 2
    assert len({UUID(c.args[1]) for c in client.set.call_args_list}) == 2
    for call in client.set.call_args_list:
        assert call.args[0] == "compress_lock:s"
        assert call.kwargs == {"nx": True, "px": 30000}
    client.lrange.assert_not_called()
    memory._release_script.assert_not_called()
    memory.entropy_manager.embedding_client.encode.assert_not_called()
    memory.entropy_manager.llm_client.chat.assert_not_awaited()


async def test_restore_and_writes_run_in_background_per_session(memory):
    entered, resume = asyncio.Event(), asyncio.Event()
    chat = memory.entropy_manager.llm_client.chat

    async def pause(**kwargs):
        if chat.await_count == 2:
            entered.set()
        await resume.wait()
        return "ok"

    chat.side_effect = pause
    assert await asyncio.wait_for(memory.restore_session("one", [{"role": "user", "content": "a"}]), 2)
    await asyncio.wait_for(memory.add_message("two", "assistant", "b"), 2)
    await asyncio.wait_for(entered.wait(), 2)
    await asyncio.wait_for(memory.add_message("one", "assistant", "c"), 2)
    await memory._maybe_compress_incremental_redis("one")
    assert memory.redis_client.set.call_count == 2
    assert chat.await_count == 2
    resume.set()
    await asyncio.gather(*memory._compression_tasks)
    assert memory._compress_script.call_count == 2


@pytest.mark.parametrize("failure", [
    "read", "embedding", "llm", "blank", "invalid", "no_client", "no_dialogue", "malformed",
    "lua", "release", "acquire", "invalid_vector",
])
async def test_failure_preserves_history_and_redacts_errors(memory, failure):
    client = memory.redis_client
    manager = memory.entropy_manager
    secret = "never-log-this-content"
    error = RuntimeError(secret)
    if failure == "read":
        client.lrange.side_effect = error
    elif failure == "embedding":
        manager.embedding_client.encode.side_effect = error
    elif failure == "invalid_vector":
        manager.embedding_client.encode.side_effect = lambda *a, **kw: np.full((21, 1), np.nan)
    elif failure == "llm":
        manager.llm_client.chat.side_effect = error
    elif failure == "blank":
        manager.llm_client.chat.return_value = "   \n"
    elif failure == "invalid":
        manager.llm_client.chat.return_value = {"error": secret}
    elif failure == "no_client":
        manager.llm_client = None
    elif failure == "no_dialogue":
        client.lrange.return_value = [json.dumps({"role": "tool", "content": secret})] * 21
    elif failure == "malformed":
        client.lrange.return_value = [secret]
    elif failure == "lua":
        memory._compress_script.side_effect = error
    elif failure == "release":
        client.lrange.return_value = []
        memory._release_script.side_effect = error
    else:
        client.set.side_effect = error

    logs = []
    sink = logger.add(logs.append)
    try:
        await memory._maybe_compress_incremental_redis("s")
        client.pipeline.side_effect = None
        client.pipeline.return_value.execute.return_value = ([secret], secret)
        assert not await memory.get_recent_messages("s")
    finally:
        logger.remove(sink)
    owner = client.set.call_args.args[1]
    assert secret not in "".join(logs) and owner not in "".join(logs)
    memory._release_script.assert_called_once_with(keys=["compress_lock:s"], args=[owner])
    assert memory._compress_script.call_count == int(failure == "lua")
    client.setex.assert_not_called()
    client.ltrim.assert_not_called()
    client.delete.assert_not_called()
    assert not memory._compressing


@pytest.mark.parametrize("stop", ["renew_lost", "renew_error", "cancel", "timeout", "shutdown"])
async def test_abandon_inflight_summary_and_reap_watchdog(memory, stop):
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def blocked(**kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    memory.entropy_manager.llm_client.chat.side_effect = blocked
    if stop.startswith("renew"):
        watch = memory._watch_redis_lock

        async def watch_after_model_started(*args):
            await entered.wait()
            await watch(*args)

        memory._watch_redis_lock = watch_after_model_started
        memory._renew_interval = 0.01
        if stop == "renew_error":
            memory._renew_script.side_effect = TimeoutError()
        else:
            memory._renew_script.return_value = 0
    if stop == "timeout":
        memory._compression_timeout = 0.15

    task = memory._start_redis_compression("s")
    await asyncio.wait_for(entered.wait(), 2)
    if stop == "shutdown":
        await memory.shutdown()
        assert task.cancelled()
    elif stop == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await asyncio.wait_for(task, 2)
    assert cancelled.is_set()
    assert not memory._compression_tasks and not memory._compressing
    memory._compress_script.assert_not_called()
    memory._release_script.assert_called_once()
    if stop.startswith("renew"):
        memory._renew_script.assert_called_once_with(
            keys=["compress_lock:s"], args=[memory.redis_client.set.call_args.args[1], 30000]
        )


async def test_cancel_during_set_waits_for_owner_before_release(memory):
    entered, resume = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    order = []

    def acquire(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert resume.wait(2)
        order.append("set")
        return True

    memory.redis_client.set.side_effect = acquire
    memory._release_script.side_effect = lambda **kwargs: order.append("release")
    task = memory._start_redis_compression("s")
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert order == ["set", "release"]
    assert not memory._compressing


async def test_cancel_before_task_starts(memory):
    memory._start_redis_compression("s")
    await memory.shutdown()
    assert not memory._compressing
    memory.redis_client.set.assert_not_called()


async def test_session_replaced_before_lrange(memory):
    memory.redis_client.get.side_effect = None
    memory.redis_client.get.return_value = "new-owner"
    await memory._maybe_compress_incremental_redis("s")
    memory.entropy_manager.embedding_client.encode.assert_not_called()
    memory.entropy_manager.llm_client.chat.assert_not_awaited()
    memory._compress_script.assert_not_called()


async def test_worker_does_not_publish_summary_to_request_trace(memory):
    observed = []

    async def chat(**kwargs):
        observed.append(get_current_trace_id())
        return "ok"

    memory.entropy_manager.llm_client.chat.side_effect = chat
    token = _current_trace_id.set("request")
    try:
        await memory._maybe_compress_incremental_redis("s")
        assert get_current_trace_id() == "request"
        assert observed == [None]
    finally:
        _current_trace_id.reset(token)


def test_delete_in_cold_worker_does_not_initialize_model(monkeypatch):
    monkeypatch.setenv("SHORT_TERM_MEMORY_STORAGE", "redis")
    with patch("redis.Redis") as factory:
        ShortTermMemory.clear_deleted_session("s")
        client = factory.return_value.__enter__.return_value
        client.eval.assert_called_once_with(
            short_term_module._CLEAR_LUA, 3, "wm:s", "summary:s", "compress_lock:s"
        )
        assert ShortTermMemory._instance is None


async def test_merge_schedules_compression_and_invalidates_child(memory):
    memory.merge_sub_session("main", "child", "answer")
    await asyncio.gather(*memory._compression_tasks)
    message = json.loads(memory._write_script.call_args.kwargs["args"][2])
    assert message["role"] == "assistant" and message["content"] == "answer"
    memory.redis_client.eval.assert_called_once_with(
        short_term_module._CLEAR_LUA, 3, "wm:child", "summary:child", "compress_lock:child"
    )
    memory._compress_script.assert_called_once()
    memory.clear_deleted_session("main")
    assert memory.redis_client.eval.call_args.args[2:] == ("wm:main", "summary:main", "compress_lock:main")


async def test_upstream_error_and_unknown_status_never_echo_payload(memory, mock_llm_client):
    sensitive = "REDACT-UPSTREAM-PAYLOAD"
    mock_llm_client.client.chat.completions.create = AsyncMock(side_effect=RuntimeError(sensitive))
    memory.entropy_manager.llm_client = mock_llm_client
    logs = []
    sink = logger.add(logs.append)
    try:
        await memory._maybe_compress_incremental_redis("s")
        memory._compress_script.assert_not_called()
        memory.entropy_manager.llm_client = Mock(chat=AsyncMock(return_value="ok"))
        memory._compress_script.return_value = sensitive
        await memory._maybe_compress_incremental_redis("s")
        memory._compress_script.assert_called_once()
        assert memory._release_script.call_count == 2
    finally:
        logger.remove(sink)
    assert "UNKNOWN" in "".join(logs)
    assert sensitive not in "".join(logs)
