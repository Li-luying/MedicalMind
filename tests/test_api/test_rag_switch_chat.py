"""管理员策略到网页对话的联动。仅运行本机 ASGI 路由，隔离配置、会话库和模型。"""

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from httpx import ASGITransport, AsyncClient

from mediZJ.api import auth
from mediZJ.api.main import app
from mediZJ.api.models.chat import ChatRequest
from mediZJ.api.services import chat_service as chat
from mediZJ.api.services import rag_strategy
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import login_payload

URL = "/api/knowledge/rag-strategy"


@pytest.fixture
def coordinator(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_strategy, "_DIRECTORY", tmp_path / "rag")
    db = object.__new__(SessionDB)
    db.__init__(str(tmp_path / "chat.db"))
    monkeypatch.setattr(auth, "_auth_service", auth.AuthService(db))
    monkeypatch.setattr(chat, "_session_db", db)
    monkeypatch.setattr(chat, "_TRACE_AVAIL", False)
    monkeypatch.setattr(chat, "_restore_short_term", AsyncMock())
    monkeypatch.setattr(chat, "_read_experiences", lambda *_: {})
    monkeypatch.setattr(chat, "_save_session_events", lambda *_: None)
    monkeypatch.setattr(chat, "_persist_session_turn", lambda *_: {})
    factory = Mock()
    factory.return_value.process = AsyncMock(return_value={"answer": "ok"})
    factory.return_value.run_graph = AsyncMock(side_effect=lambda *a, **kw: {"answer": "ok"})
    factory.return_value.compose_result.side_effect = lambda question, result, *a, **kw: result
    monkeypatch.setattr(chat, "SwarmCoordinator", factory)
    return factory


@pytest.fixture
async def admin(coordinator):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        login = await client.post("/api/auth/login", json=login_payload("admin"))
        assert login.status_code == 200
        yield client


async def test_both_web_endpoints_use_admin_strategy_not_user_context(admin, coordinator):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as user:
        login = await user.post("/api/auth/login", json=login_payload("normal_user"))
        assert login.status_code == 200
        for strategy in ("adaptive", "classic"):
            assert (await admin.put(URL, json={"strategy": strategy})).status_code == 200
            enabled = strategy == "adaptive"
            forged = {"adaptive_rag": not enabled, "rag_strategy": "classic" if enabled else "adaptive"}
            body = {"question": "示例问题", "context": forged, "user_id": "admin"}
            regular = await user.post("/api/chat", json=body)
            assert regular.json()["answer"] == "ok"
            stream = await user.post("/api/chat/stream", json=body)
            assert json.loads(stream.text.splitlines()[-1])["event"] == "done"

            calls = coordinator.call_args_list[-2:]
            assert len(calls) == 2
            assert all(call.kwargs["adaptive_rag"] is enabled for call in calls)
            assert all(call.kwargs["user_id"] == login.json()["user_id"] for call in calls)
            regular_context = coordinator.return_value.process.await_args.kwargs["context"]
            stream_context = coordinator.return_value.build_initial_state.call_args.args[1]
            assert not forged.keys() & (regular_context.keys() | stream_context.keys())


async def test_switch_after_stream_start_applies_only_to_next_request(admin, coordinator):
    assert (await admin.put(URL, json={"strategy": "adaptive"})).status_code == 200
    client = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    async with aclosing(chat.chat_stream(ChatRequest(question="示例"), client)) as stream:
        assert json.loads(await anext(stream))["event"] == "start"
        assert (await admin.put(URL, json={"strategy": "classic"})).status_code == 200
        assert (await chat.chat_non_stream(ChatRequest(question="新请求"))).answer == "ok"
        events = [json.loads(chunk) async for chunk in stream]
        assert events[-1]["event"] == "done"
    # 后发的普通请求先创建协调器，挂起的流式请求仍沿用 start 之前的策略。
    regular, streamed = coordinator.call_args_list
    assert regular.kwargs["adaptive_rag"] is False
    assert streamed.kwargs["adaptive_rag"] is True


async def test_switch_during_non_stream_context_preparation(admin, coordinator, monkeypatch):
    entered, resume = asyncio.Event(), asyncio.Event()

    async def prepare(*_):
        entered.set()
        await resume.wait()
        return {}

    monkeypatch.setattr(chat, "_prepare_context", prepare)
    task = asyncio.create_task(chat.chat_non_stream(ChatRequest(question="示例")))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert (await admin.put(URL, json={"strategy": "adaptive"})).status_code == 200
    finally:
        resume.set()
        await asyncio.wait_for(task, 2)
    assert coordinator.call_args.kwargs["adaptive_rag"] is False


async def test_corrupt_config_keeps_chat_available_and_reports_admin_error(admin, coordinator):
    assert (await admin.put(URL, json={"strategy": "adaptive"})).status_code == 200
    path = rag_strategy._DIRECTORY / "strategy.json"
    path.write_text("broken")
    assert (await admin.get(URL)).status_code == 503
    request = ChatRequest(question="示例")
    assert (await chat.chat_non_stream(request)).answer == "ok"
    client = SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
    events = [json.loads(chunk) async for chunk in chat.chat_stream(request, client)]
    assert events[-1]["event"] == "done"
    assert [call.kwargs["adaptive_rag"] for call in coordinator.call_args_list] == [False, False]
    assert path.read_text() == "broken"
