"""在无 TCP、无持久化的临时 Redis 上验证短期记忆的 Lua 和并发行为。"""

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import numpy as np
import pytest
import redis

from mediZJ.memory.short_term import ShortTermMemory

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def server():
    binary = shutil.which(os.getenv("REDIS_SERVER_BINARY", "redis-server"))
    if not binary:
        pytest.skip("需要 redis-server 或 REDIS_SERVER_BINARY，禁止连接现有实例")

    # macOS 的 Unix socket 路径有长度限制，避免使用很深的 pytest 临时目录。
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        socket_path = str(Path(directory) / "redis.sock")
        process = subprocess.Popen(
            [
                os.path.abspath(binary), "--port", "0", "--unixsocket", socket_path,
                "--unixsocketperm", "700", "--save", "", "--appendonly", "no",
            ],
            cwd=directory,
        )
        client = redis.Redis(unix_socket_path=socket_path, decode_responses=True, socket_timeout=2)
        try:
            deadline = time.monotonic() + 5
            while True:
                try:
                    if client.ping():
                        break
                except redis.ConnectionError:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            yield client
        finally:
            client.close()
            process.terminate()
            process.wait(timeout=5)


@pytest.fixture
async def manager(server, monkeypatch):
    """各管理器独立初始化，只有临时 Redis 是共享的。"""
    instances = []
    monkeypatch.setenv("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "30000")
    monkeypatch.setenv("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "10000")

    def create() -> ShortTermMemory:
        embedding = Mock()
        embedding.encode.side_effect = lambda texts, **kwargs: np.eye(len(texts))
        llm = Mock(chat=AsyncMock(return_value="新摘要"))
        client = redis.Redis(
            unix_socket_path=server.connection_pool.connection_kwargs["path"],
            decode_responses=True,
            socket_timeout=2,
        )
        with (
            patch.object(ShortTermMemory, "_instance", None),
            patch("mediZJ.memory.short_term.load_embedding_model", return_value=embedding),
            patch("redis.Redis", return_value=client),
        ):
            memory = ShortTermMemory(storage_type="redis", ttl_seconds=120, llm_client=llm)
        assert memory.storage_type == "redis"
        instances.append(memory)
        return memory

    yield create
    for memory in instances:
        await memory.shutdown()
        memory.redis_client.close()


def _message(i: int) -> dict[str, str]:
    return {"role": "user" if i % 2 else "assistant", "content": f"M{i}", "timestamp": str(i)}


@pytest.fixture
def sid(server):
    session_id = f"test:{uuid4()}"
    server.lpush(f"wm:{session_id}", *(json.dumps(_message(i)) for i in range(1, 27)))
    server.expire(f"wm:{session_id}", 30)
    server.set(f"summary:{session_id}", '{"role":"assistant","content":"旧摘要"}', ex=30)
    return session_id


@asynccontextmanager
async def _pending_summary(memory: ShortTermMemory, sid: str):
    entered, resume = asyncio.Event(), asyncio.Event()

    async def chat(**kwargs):
        entered.set()
        await resume.wait()
        return "新摘要"

    memory.entropy_manager.llm_client.chat.side_effect = chat
    task = asyncio.create_task(memory._maybe_compress_incremental_redis(sid))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        yield resume
    finally:
        resume.set()
        await asyncio.wait_for(task, timeout=3)


@pytest.mark.parametrize("extra, prompt_count", [(0, 21), (2, 21), (10, 21), (2, 17)])
async def test_concurrent_append_and_consistent_read(server, manager, sid, extra, prompt_count):
    first, second = manager(), manager()
    wm, summary, lock = f"wm:{sid}", f"summary:{sid}", f"compress_lock:{sid}"
    previous = server.get(summary)
    if prompt_count == 17:
        # 前 17 个单位向量两两相似度 0.94² < 0.9，后 4 个与它们的相似度均为 0.94。
        vectors = np.zeros((21, 18))
        vectors[:17, 0] = 0.94
        vectors[:17, 1:] = np.eye(17) * np.sqrt(1 - 0.94**2)
        vectors[17:, 0] = 1
        first.entropy_manager.embedding_client.encode.side_effect = lambda *a, **kw: vectors

    async def write_and_read():
        await second._maybe_compress_incremental_redis(sid)
        second.entropy_manager.embedding_client.encode.assert_not_called()
        second.entropy_manager.llm_client.chat.assert_not_awaited()
        for i in range(27, 27 + extra):
            msg = _message(i)
            await first.add_message(sid, msg["role"], msg["content"])
        return await first.get_recent_messages(sid, limit=None)

    async with _pending_summary(first, sid) as resume:
        assert 0 < server.pttl(lock) <= 30000
        before = await asyncio.wait_for(write_and_read(), timeout=2)
        expected = [f"M{i}" for i in range(1, 27 + extra)]
        assert [m["content"] for m in before] == ["旧摘要", *expected]
        resume.set()
        reads = await asyncio.gather(*(second.get_recent_messages(sid, None) for _ in range(8)))

    chat = first.entropy_manager.llm_client.chat
    chat.assert_awaited_once()
    prompt = chat.await_args.kwargs["messages"][-1]["content"]
    assert re.findall(r"M\d+", prompt) == expected[:prompt_count]
    old, new = server.get(summary).splitlines()
    assert old == previous
    assert json.loads(new) == {"role": "assistant", "content": "[语义摘要] 新摘要"}
    after = await second.get_recent_messages(sid, limit=None)
    assert [m["content"] for m in after] == ["旧摘要", "[语义摘要] 新摘要", *expected[21:]]
    assert all(snapshot in (before, after) for snapshot in reads)
    assert server.llen(wm) == 5 + extra
    assert all(30 < server.ttl(key) <= 120 for key in (wm, summary))
    assert not server.exists(lock)


async def test_commit_response_lost_no_replay(server, manager, sid):
    memory = manager()
    commit = memory._compress_script

    def lost_response(*args, **kwargs):
        assert commit(*args, **kwargs) == "SUCCESS"
        raise redis.TimeoutError("response lost")

    memory._compress_script = Mock(side_effect=lost_response)
    await memory._maybe_compress_incremental_redis(sid)
    memory._compress_script.assert_called_once()
    assert server.llen(f"wm:{sid}") == 5
    lines = server.get(f"summary:{sid}").splitlines()
    assert [json.loads(line)["content"] for line in lines] == ["旧摘要", "[语义摘要] 新摘要"]
    assert not server.exists(f"compress_lock:{sid}")


async def test_renewal_survives_initial_lease(server, manager, sid, monkeypatch):
    monkeypatch.setenv("SHORT_TERM_COMPRESS_LOCK_TTL_MS", "600")
    monkeypatch.setenv("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", "100")
    first, second = manager(), manager()
    loop = asyncio.get_running_loop()
    renewed = asyncio.Event()
    renew = first._renew_script
    deadline = float("inf")

    def observed_renewal(*args, **kwargs):
        result = renew(*args, **kwargs)
        if result == 1 and time.monotonic() >= deadline:
            loop.call_soon_threadsafe(renewed.set)
        return result

    first._renew_script = observed_renewal
    lock = f"compress_lock:{sid}"
    async with _pending_summary(first, sid):
        owner = server.get(lock)
        assert owner and 0 < server.pttl(lock) <= 600
        deadline = time.monotonic() + 0.6
        await asyncio.wait_for(renewed.wait(), timeout=3)
        await second._maybe_compress_incremental_redis(sid)
        second.entropy_manager.llm_client.chat.assert_not_awaited()
        assert server.get(lock) == owner
    assert not server.exists(lock)
    assert server.llen(f"wm:{sid}") == 5


@pytest.mark.parametrize("change", ["takeover", "clear", "expire", "restore", "recreate"])
async def test_stale_task_cannot_commit_or_release_successor(server, manager, sid, change):
    first, second = manager(), manager()
    second.entropy_manager = None
    wm, summary, lock = f"wm:{sid}", f"summary:{sid}", f"compress_lock:{sid}"
    async with _pending_summary(first, sid):
        if change == "takeover":
            assert server.pexpire(lock, 0)
            assert server.set(lock, "successor", nx=True, px=30000)
        elif change == "clear":
            second.clear_session(sid)
            assert not server.exists(wm, summary, lock)
        else:
            assert server.pexpire(wm, 0)
            if change == "restore":
                # 即使完整回填相同的消息，旧任务也已失去提交权限。
                assert await second.restore_session(sid, [_message(i) for i in range(1, 27)])
                assert not server.exists(lock, summary)
            elif change == "recreate":
                await second.add_message(sid, "user", "新会话")
                assert not server.exists(lock, summary)
        raw, old = server.lrange(wm, 0, -1), server.get(summary)
    assert server.lrange(wm, 0, -1) == raw
    assert server.get(summary) == old
    assert server.get(lock) == ("successor" if change == "takeover" else None)


def test_lua_rejects_invalid_inputs_before_mutating(server, manager, sid):
    memory = manager()
    wm, summary, lock = f"wm:{sid}", f"summary:{sid}", f"compress_lock:{sid}"
    owner = str(uuid4())
    server.set(lock, owner, px=30000)
    raw, old = server.lrange(wm, 0, -1), server.get(summary)
    new = '{"role":"assistant","content":"[语义摘要] 新摘要"}'

    def commit(token=owner, count=21, ttl=120, value=new):
        return memory._compress_script(
            keys=[wm, summary, lock], args=[token, count, 5, ttl, value, raw[-1], raw[5]]
        )

    assert commit(token="expired") == "LOCK_LOST"
    assert commit(count=0) == "INVALID_MESSAGE_COUNT"
    assert commit(count=22) == "INVALID_MESSAGE_COUNT"
    for ttl in (0, -1, "1.2", "bad"):
        assert commit(ttl=ttl) == "INVALID_TTL"
    for value in ("", " ", "{", '{"role":"assistant","content":""}',
                  '{"role":"assistant","content":"[语义摘要]   "}'):
        assert commit(value=value) == "INVALID_SUMMARY"
    assert server.lrange(wm, 0, -1) == raw
    assert server.get(summary) == old
    server.lset(wm, -1, "replaced")
    assert commit() == "SESSION_CHANGED"
    server.lset(wm, -1, raw[-1])

    server.delete(summary)
    server.lpush(summary, "wrong-type")
    assert commit() == "INVALID_KEY_TYPE"
    assert server.lrange(wm, 0, -1) == raw
    assert server.lrange(summary, 0, -1) == ["wrong-type"]
    server.set(summary, old)
    server.set(wm, "wrong-type")
    assert commit() == "INVALID_KEY_TYPE"
    assert server.get(wm) == "wrong-type"
    server.delete(wm)
    assert commit() == "SESSION_NOT_FOUND"
    assert server.get(summary) == old
    assert server.get(lock) == owner


async def test_restore_once_across_workers_and_first_summary(server, manager):
    sid = f"test:{uuid4()}"
    first, second = manager(), manager()
    messages = [_message(i) for i in range(1, 27)]
    result = await asyncio.gather(
        first.restore_session(sid, messages), second.restore_session(sid, messages)
    )
    assert sorted(result) == [False, True]
    await asyncio.gather(*first._compression_tasks, *second._compression_tasks)
    assert server.llen(f"wm:{sid}") == 5
    assert json.loads(server.get(f"summary:{sid}"))["content"] == "[语义摘要] 新摘要"
    assert not server.exists(f"compress_lock:{sid}")


@pytest.mark.parametrize("failure", ["embedding", "llm", "cancel", "renewal", "lua"])
async def test_failed_compression_preserves_raw_bytes(server, manager, sid, failure):
    memory = manager()
    wm, summary, lock = memory._redis_keys(sid)
    raw, old = server.lrange(wm, 0, -1), server.get(summary)
    if failure in {"cancel", "renewal"}:
        entered = asyncio.Event()

        async def pause(**kwargs):
            entered.set()
            await asyncio.Event().wait()

        memory.entropy_manager.llm_client.chat.side_effect = pause
        if failure == "renewal":
            memory._renew_interval = 0.01
            memory._renew_script = Mock(side_effect=redis.ConnectionError())
        task = memory._start_redis_compression(sid)
        if failure == "cancel":
            await asyncio.wait_for(entered.wait(), 2)
            await memory.shutdown()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
    else:
        if failure == "embedding":
            memory.entropy_manager.embedding_client.encode.side_effect = RuntimeError()
        elif failure == "llm":
            memory.entropy_manager.llm_client.chat.return_value = "   "
        else:
            memory._compress_script = memory.redis_client.register_script("error('test')")
        await memory._maybe_compress_incremental_redis(sid)
    assert not server.exists(lock)
    assert server.lrange(wm, 0, -1) == raw
    assert server.get(summary) == old
