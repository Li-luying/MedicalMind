"""Mem0 integration boundaries with a local SDK double."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mediZJ.memory import long_term


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setattr(long_term, "ENTROPY_ENABLED", False)
    monkeypatch.setattr(long_term, "MEM0_AVAILABLE", True)
    factory = Mock()
    monkeypatch.setattr(long_term, "MemoryClient", factory, raising=False)
    yield factory
    long_term.clear_mem0_clients()


async def test_no_mem0_credentials_never_invokes_sdk(sdk, monkeypatch):
    monkeypatch.delenv("MEM0_API_KEY", raising=False)
    memory = long_term.LongTermMemory()
    assert not memory.enabled
    assert await memory.search_similar_sessions("test") == []
    assert await memory.add_session_summary("sid", "q", "a") is None
    sdk.assert_not_called()


async def test_mem0_lazy_auth_off_loop_and_scoped_round_trip(sdk):
    loop_thread = threading.get_ident()
    client = Mock()
    client.search.return_value = {"results": [
        None,
        {"user_id": "mediZJ_user_other", "memory": "excluded"},
        {"id": "hit", "text": "ok", "metadata": None},
        {"user_id": "mediZJ_user_fixture", "memory": "fact", "metadata": {"timestamp": "t"}},
    ]}
    client.add.return_value = {"id": "saved", "results": []}

    def connect(**kwargs):
        assert threading.get_ident() != loop_thread
        return client

    sdk.side_effect = connect
    memory = long_term.LongTermMemory(user_id="fixture")
    sdk.assert_not_called()
    assert await memory.search_similar_sessions("q", limit=0) == []
    sdk.assert_not_called()
    hits, saved = await asyncio.gather(
        memory.search_similar_sessions("q", limit=2),
        memory.add_session_summary("sid", "q", "a"),
    )
    sdk.assert_called_once()
    assert [h["content"] for h in hits] == ["ok", "fact"]
    assert hits[0]["metadata"] == {}
    assert hits[1]["timestamp"] == "t"
    assert saved == "saved"
    assert client.add.call_args.kwargs["user_id"] == "mediZJ_user_fixture"
    assert client.search.call_args.kwargs["user_id"] == "mediZJ_user_fixture"


@pytest.mark.parametrize(("payload", "expected"), [
    ({"results": [None, {"id": "one"}]}, "one"), ([], None), ({"results": []}, None),
    ({"results": None}, None), ("opaque", "opaque"),
])
async def test_mem0_response_formats(sdk, payload, expected):
    sdk.return_value.add.return_value = payload
    assert await long_term.LongTermMemory().add_session_summary("s", "q", "a") == expected


async def test_mem0_connection_failure_does_not_abort_chat(sdk):
    sdk.side_effect = OSError("unavailable")
    memory = long_term.LongTermMemory()
    assert await memory.search_similar_sessions("q") == []
    assert await memory.add_session_summary("s", "q", "a") is None


async def test_cancel_during_init_does_not_start_late_write(sdk):
    started, resume, finished = threading.Event(), threading.Event(), threading.Event()
    client = Mock()

    def connect(**kwargs):
        started.set()
        resume.wait(timeout=2)
        finished.set()
        return client

    sdk.side_effect = connect
    memory = long_term.LongTermMemory()
    save = asyncio.create_task(memory.add_session_summary("s", "q", "a"))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        save.cancel()
        with pytest.raises(asyncio.CancelledError):
            await save
    finally:
        resume.set()
    assert await asyncio.to_thread(finished.wait, 1)
    client.add.assert_not_called()


async def test_reuse_is_scoped_by_user_and_credentials_without_caching_answers(sdk):
    def client_for(api_key):
        client = Mock()
        client.search.side_effect = lambda query, user_id, limit: [
            {"memory": query, "user_id": user_id}
        ]
        return client

    sdk.side_effect = client_for
    first = long_term.LongTermMemory({"api_key": "a"}, user_id="alice")
    other = long_term.LongTermMemory({"api_key": "a"}, user_id="bob")
    rotated = long_term.LongTermMemory({"api_key": "b"}, user_id="alice")
    again = long_term.LongTermMemory({"api_key": "a"}, user_id="alice")
    for i, memory in enumerate((first, other, rotated, again)):
        hits = await memory.search_similar_sessions(str(i), timeout_seconds=1.5)
        assert hits[0]["content"] == str(i)
    assert [call.kwargs["api_key"] for call in sdk.call_args_list] == ["a", "a", "b"]


async def test_slow_auth_shared_across_turns_but_timeout_never_triggers_late_search(sdk):
    started, resume = threading.Event(), threading.Event()
    client = Mock()
    client.add.return_value = "ok"

    def connect(**kwargs):
        started.set()
        resume.wait(2)
        return client

    sdk.side_effect = connect
    save = asyncio.create_task(long_term.LongTermMemory().add_session_summary("s", "q", "a"))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        memory = long_term.LongTermMemory()
        assert await memory.search_similar_sessions("skip", timeout_seconds=0) == []
        assert await memory.search_similar_sessions("late", timeout_seconds=0.02) == []
        assert not save.done()
    finally:
        resume.set()

    assert await save == "ok"
    sdk.assert_called_once()
    client.search.assert_not_called()


async def test_timeout_covers_dedup_without_waiting_for_background_thread(sdk, monkeypatch):
    started, resume, completed = threading.Event(), threading.Event(), threading.Event()
    loop_thread = threading.get_ident()
    sdk.return_value.search.return_value = [{"memory": "one"}, {"memory": "two"}]

    def deduplicate(hits):
        started.set()
        resume.wait(2)
        completed.set()
        return hits

    def load_model():
        assert threading.get_ident() != loop_thread
        return object()

    monkeypatch.setattr(long_term, "ENTROPY_ENABLED", True)
    monkeypatch.setattr(long_term, "load_embedding_model", load_model)
    monkeypatch.setattr(
        long_term, "MemoryEntropyManager",
        lambda embedding_client: SimpleNamespace(deduplicate_sessions=deduplicate),
    )
    memory = long_term.LongTermMemory()
    try:
        assert await memory.search_similar_sessions("q", timeout_seconds=0.15) == []
        assert started.is_set() and not completed.is_set()
    finally:
        resume.set()
    assert await asyncio.to_thread(completed.wait, 1)
    assert len(await memory.search_similar_sessions("q")) == 2


async def test_failed_auth_is_retried_on_the_next_request(sdk):
    client = Mock()
    client.search.return_value = [{"memory": "ok"}]
    sdk.side_effect = [OSError("network"), client]
    memory = long_term.LongTermMemory()
    assert await memory.search_similar_sessions("q") == []
    assert (await memory.search_similar_sessions("q"))[0]["content"] == "ok"
    assert sdk.call_count == 2


async def test_cache_eviction_and_shutdown_release_transports_after_active_requests(sdk, monkeypatch):
    monkeypatch.setattr(long_term, "_CLIENT_LIMIT", 1)
    started, resume = threading.Event(), threading.Event()
    closed = []

    class Client:
        def __init__(self, api_key):
            self.client = SimpleNamespace(close=lambda: closed.append(api_key))

        def search(self, **kwargs):
            if kwargs["query"] == "slow":
                started.set()
                resume.wait(2)
            return []

    sdk.side_effect = Client
    first = long_term.LongTermMemory({"api_key": "a"})
    second = long_term.LongTermMemory({"api_key": "b"})
    read = asyncio.create_task(first.search_similar_sessions("slow"))
    try:
        assert await asyncio.to_thread(started.wait, 1)
        assert await second.search_similar_sessions("fast") == []
        sdk.assert_called()
        assert not closed
        long_term.clear_mem0_clients()
        assert closed == ["b"]
    finally:
        resume.set()
    assert await read == []
    assert closed == ["b", "a"]
