"""ASGI 边界测试，使用可控的等待点，不需要网络或大模型。"""

import asyncio
from contextvars import ContextVar

import pytest

from mediZJ.api.services import chat_response
from mediZJ.api.services.chat_response import ChatStreamResponse


@pytest.fixture(autouse=True)
def short_heartbeat(monkeypatch):
    monkeypatch.setattr(chat_response, "_HEARTBEAT_SECONDS", 0.015)


async def test_idle_before_first_event_and_during_answer():
    events = []
    ping = asyncio.Event()
    trace = ContextVar("trace", default="none")

    async def stream():
        token = trace.set("started")
        try:
            await ping.wait()
            ping.clear()
            yield "first\n"
            await ping.wait()
            assert trace.get() == "started"
            yield "done\n"
        finally:
            trace.reset(token)

    async def send(message):
        events.append(message)
        if message.get("body") == b"\n":
            ping.set()

    response = ChatStreamResponse(stream())
    await asyncio.wait_for(response.stream_response(send), 1)
    assert response.headers["x-accel-buffering"] == "no"
    assert events[0]["type"] == "http.response.start"
    assert [r["body"] for r in events[1:]] == [b"\n", b"first\n", b"\n", b"done\n", b""]
    assert events[-1]["more_body"] is False
    assert trace.get() == "none"


@pytest.mark.parametrize("failed", [b"\n", b"answer\n"])
async def test_disconnect_during_write_closes_source(failed):
    closed = asyncio.Event()

    async def stream():
        try:
            yield "answer\n"
            await asyncio.Event().wait()
        finally:
            closed.set()

    async def send(message):
        if message.get("body") == failed:
            raise OSError("closed")

    with pytest.raises(OSError):
        await asyncio.wait_for(ChatStreamResponse(stream()).stream_response(send), 1)
    assert closed.is_set()


async def test_no_concurrent_writes_or_ping_after_a_slow_send():
    bodies = []
    busy = False

    async def stream():
        yield "text\n"

    async def send(message):
        nonlocal busy
        assert not busy
        busy = True
        if message.get("body") == b"text\n":
            await asyncio.sleep(0.04)
        if "body" in message:
            bodies.append(message["body"])
        busy = False

    await asyncio.wait_for(ChatStreamResponse(stream()).stream_response(send), 1)
    assert bodies == [b"text\n", b""]


async def test_asgi_disconnect_reclaims_the_answer_producer():
    started = asyncio.Event()
    finished = asyncio.Event()

    async def stream():
        try:
            started.set()
            await asyncio.Event().wait()
            yield "late"
        finally:
            await asyncio.sleep(0)
            finished.set()

    async def disconnect():
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        assert "late" not in str(message)

    response = ChatStreamResponse(stream())
    await asyncio.wait_for(
        response({"type": "http", "asgi": {"spec_version": "2.3"}}, disconnect, send), 1
    )
    assert finished.is_set()
