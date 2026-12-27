"""Mem0 integration boundaries with a local SDK double."""
import asyncio
import threading
from unittest.mock import Mock

import pytest

from mediZJ.memory import long_term


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.setattr(long_term, "ENTROPY_ENABLED", False)
    monkeypatch.setattr(long_term, "MEM0_AVAILABLE", True)
    factory = Mock()
    monkeypatch.setattr(long_term, "MemoryClient", factory, raising=False)
    return factory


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
