"""Regression checks for NDJSON delivery, stale answers and session cleanup."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mediZJ.api.models.chat import AnswerRequest, ChatRequest
from mediZJ.api.routers.chat import submit_answer
from mediZJ.api.services import chat_service as chat
from mediZJ.api.services import session_runtime as runtime
from mediZJ.api.services.session_service import _build_detail_from_db
from mediZJ.swarm.events import Event, EventType


class ImmediateCoordinator:
    """Emit a question and interrupt in one event-loop tick."""

    def __init__(self, event_callback, **kwargs):
        self.emit = event_callback
        self.ltm_save_task = None

    def build_graph(self, **kwargs):
        return object()

    def build_initial_state(self, *args):
        return {}

    async def run_graph(self, graph, initial_state, config, resume=None):
        if resume is None:
            self.emit(Event(
                type=EventType.AGENT_QUESTIONNAIRE,
                source_agent="lead",
                data={"questionnaire_id": "form-one", "questionnaire_data": {"questions": []}},
            ))
            return {"_interrupted": True}
        self.emit(Event(
            type=EventType.AGENT_CONTENT_DELTA,
            source_agent="lead",
            data={"token": "收到", "is_final": True},
        ))
        return {"answer": resume["q0"]}

    def compose_result(self, question, result, *args, **kwargs):
        return result


@pytest.fixture
def stream_env(monkeypatch):
    from mediZJ.evolution import EvolutionService

    monkeypatch.setattr(EvolutionService, "get_runtime_context", lambda *args: {})
    monkeypatch.setattr(chat, "SwarmCoordinator", ImmediateCoordinator)
    monkeypatch.setattr(chat, "_TRACE_AVAIL", False)
    monkeypatch.setattr(chat, "_restore_short_term", AsyncMock())
    monkeypatch.setattr(chat, "_save_session_events", lambda *args: None)
    monkeypatch.setattr(chat, "_persist_session_turn", lambda *args: {})
    return SimpleNamespace(is_disconnected=AsyncMock(return_value=False))


def assert_released(sid):
    assert runtime.get_runtime(sid) is None
    assert sid not in runtime._answer_queues
    assert sid not in chat._managers
    assert sid not in chat._session_owners
    assert sid not in chat._session_locks


async def test_flush_questionnaire_before_wait_and_correlate_answers(stream_env):
    sid = "instant-questionnaire"
    gen = chat.chat_stream(ChatRequest(question="test", session_id=sid, user_id="fixture"), stream_env)

    async def answer(qid):
        req = AnswerRequest(session_id=sid, questionnaire_id=qid, answers={"q0": "ok"})
        return (await submit_answer(req, {"user_id": "fixture"})).success

    try:
        assert json.loads(await anext(gen))["event"] == "start"
        item = json.loads(await asyncio.wait_for(anext(gen), timeout=1))
        assert item["event"] == "agent_questionnaire"
        assert "source_agent" not in str(item)
        assert item["data"]["data"]["questionnaire_id"] == "form-one"
        assert not await answer("stale-form")
        assert await answer("form-one")
        assert not await answer("form-one")
        rest = [json.loads(line) async for line in gen]
        assert [ev["event"] for ev in rest] == ["agent_content_delta", "done"]
        assert rest[-1]["data"]["answer"] == "ok"
    finally:
        await gen.aclose()
    assert_released(sid)


async def test_close_before_model_start_reclaims_owner(stream_env):
    sid = "aborted-early"
    gen = chat.chat_stream(ChatRequest(question="test", session_id=sid), stream_env)
    await anext(gen)
    await gen.aclose()
    assert_released(sid)


async def test_cancellation_stops_children_and_releases_lock(stream_env, monkeypatch):
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(ImmediateCoordinator, "run_graph", blocked)
    sid = "aborted-model"
    gen = chat.chat_stream(ChatRequest(question="test", session_id=sid), stream_env)
    await anext(gen)
    receiver = asyncio.create_task(anext(gen))
    await asyncio.wait_for(started.wait(), timeout=1)
    receiver.cancel()
    with pytest.raises(asyncio.CancelledError):
        await receiver
    assert stopped.is_set()
    assert_released(sid)


async def test_startup_error_ends_ndjson_once_without_internal_text(stream_env, monkeypatch):
    monkeypatch.setattr(chat, "_restore_short_term", AsyncMock(side_effect=OSError("internal detail")))
    sid = "restore-error"
    events = [json.loads(line) async for line in chat.chat_stream(
        ChatRequest(question="test", session_id=sid), stream_env
    )]
    assert [e["event"] for e in events] == ["start", "error"]
    assert events[-1]["data"]["error"] and "internal detail" not in str(events)
    assert_released(sid)


async def test_non_stream_failure_releases_manager(stream_env, monkeypatch):
    monkeypatch.setattr(chat, "_restore_short_term", AsyncMock(side_effect=RuntimeError("failed")))
    sid = "no-stream-error"
    with pytest.raises(RuntimeError):
        await chat.chat_non_stream(ChatRequest(question="test", session_id=sid))
    assert_released(sid)


def test_session_detail_preserves_uploaded_images():
    images = ["/uploads/demo.jpg"]
    detail = _build_detail_from_db({
        "session_id": "images",
        "messages": [
            {"role": "user", "content": "图片", "images": images},
            {"role": "assistant", "content": "收到", "total_tokens": 14},
        ],
    })
    assert detail.turns[0].user_message["images"] == images
    assert detail.turns[0].assistant_message["total_tokens"] == 14


@pytest.mark.asyncio
async def test_session_delete_during_stream_is_rejected(stream_env, monkeypatch):
    from fastapi import HTTPException
    from mediZJ.api.routers import sessions

    monkeypatch.setattr(sessions, "delete_session", lambda *args: True)
    sid = "delete-while-active"
    user = {"user_id": "test"}
    async with chat._session_scope(sid, "test"):
        with pytest.raises(HTTPException) as exc:
            await sessions.remove_session(sid, user)
        assert exc.value.status_code == 409
    assert (await sessions.remove_session(sid, user))["status"] == "deleted"


@pytest.mark.asyncio
async def test_history_uses_original_uncompressed_turns(monkeypatch):
    from mediZJ.api.routers.chat import get_chat_history
    from mediZJ.memory.session_db import SessionDB

    messages = [{"role": "user", "content": str(i)} for i in range(51)]
    messages[-1]["images"] = ["/uploads/test.png"]
    monkeypatch.setattr(SessionDB, "get_session", lambda *args: {"messages": messages})
    result = await get_chat_history("sid", {"user_id": "test"})
    assert len(result.messages) == 50
    assert result.messages[0].content == "1"
    assert result.messages[-1].images == ["/uploads/test.png"]


def test_chat_input_limits():
    with pytest.raises(ValueError):
        ChatRequest(question="   ")
    with pytest.raises(ValueError):
        ChatRequest(question="test", images=["/uploads/test.png"] * 6)
    with pytest.raises(ValueError):
        ChatRequest(question="test", session_id="invalid/path")
    assert ChatRequest(question="", images=["/uploads/test.png"]).images


async def test_done_already_has_replay_even_if_client_closes(stream_env, monkeypatch):
    saved = []

    async def answer(self, *a, **kw):
        return {"answer": "reply"}

    monkeypatch.setattr(ImmediateCoordinator, "run_graph", answer)
    monkeypatch.setattr(chat, "_save_session_events", lambda sid, items, result: saved.extend(items))
    sid = "close-after-done"
    gen = chat.chat_stream(ChatRequest(question="test", session_id=sid), stream_env)
    try:
        async for line in gen:
            if json.loads(line)["event"] == "done":
                break
        assert saved[-1]["event"] == "done"
        assert saved[-1]["data"]["answer"] == "reply"
    finally:
        await gen.aclose()
    assert_released(sid)


async def test_lifespan_releases_model_clients_last_on_shutdown_error(monkeypatch):
    from mediZJ.api import main
    from mediZJ.core import llm_client
    from mediZJ.swarm import swarm_coordinator

    events = []

    def record(name):
        async def callback():
            events.append(name)
            if name == "compression":
                raise RuntimeError("test failure")
        return callback

    monkeypatch.setattr(main, "start_evolution_worker", record("start"))
    monkeypatch.setattr(swarm_coordinator, "shutdown_memory_saves", record("memory"))
    monkeypatch.setattr(main, "stop_memory_compression", record("compression"))
    monkeypatch.setattr(main, "stop_evolution_worker", record("stop"))
    monkeypatch.setattr(llm_client, "close_shared_llm_clients", record("clients"))
    with pytest.raises(RuntimeError, match="test failure"):
        async with main.lifespan(main.app):
            events.append("serving")
    assert events == ["start", "serving", "memory", "compression", "stop", "clients"]


@pytest.mark.parametrize("internal", [False, True])
async def test_progress_flushes_during_provider_pause_and_hides_drafts(stream_env, monkeypatch, internal):
    release = asyncio.Event()
    replay = []

    async def run(self, *args, **kwargs):
        self.emit(Event(EventType.AGENT_THINKING, "lead_agent", {
            "phase": "clarify", "iteration": 1, "content": "内部草稿",
        }))
        await release.wait()
        self.emit(Event(EventType.AGENT_THINKING, "lead_agent", {
            "phase": "clarify", "iteration": 1, "content": "第二段草稿",
        }))
        self.emit(Event(EventType.AGENT_TOOL_STEP, "consultation_agent", {
            "tool_name": "search_knowledge", "arguments": {"query": "私人参数"},
            "result": "工具原文", "hit_count": 3, "success": True,
        }))
        self.emit(Event(EventType.TRACE_SPAN, "trace", {"name": "内部跟踪"}))
        self.emit(Event(EventType.AGENT_CONTENT_DELTA, "worker", {"token": "中间回答", "is_final": False}))
        for piece in ("正常", "回答<!-", "-followups:问题", "-->"):
            self.emit(Event(EventType.AGENT_CONTENT_DELTA, "worker", {"token": piece, "is_final": True}))
        return {"answer": "正常回答"}

    monkeypatch.setattr(ImmediateCoordinator, "run_graph", run)
    monkeypatch.setattr(chat, "_save_session_events", lambda sid, events, result: replay.extend(events))
    gen = chat.chat_stream(
        ChatRequest(question="测试", session_id="phase"), stream_env, include_internal=internal,
    )
    try:
        assert json.loads(await anext(gen))["event"] == "start"
        first = json.loads(await asyncio.wait_for(anext(gen), timeout=0.8))
        assert first == {"event": "thinking_progress", "data": {"stage": "clarify", "count": 1}}
        release.set()
        rows = [first, *[json.loads(line) async for line in gen]]
    finally:
        release.set()
        await gen.aclose()
    assert rows[-1]["event"] == "done"
    assert rows[-1]["data"]["time_to_first_token"] is not None
    assert [r["data"] for r in rows if r["event"] == "thinking_progress"] == [
        {"stage": "clarify", "count": 1}, {"stage": "searched", "count": 3},
    ]
    assert "".join(r["data"]["data"]["token"] for r in rows if r["event"] == "agent_content_delta") == "正常回答"
    assert not any(r["event"] == "agent_content_delta" for r in replay)
    assert "中间回答" not in str(rows)
    for marker in ("内部草稿", "私人参数", "工具原文", "内部跟踪"):
        assert (marker in str(rows)) is internal
        assert (marker in str(replay)) is internal
    assert_released("phase")


async def test_start_precedes_context_reads_and_history_runs_concurrently(stream_env, monkeypatch):
    import threading
    from mediZJ.evolution import EvolutionService

    entered = threading.Event()
    restored = threading.Event()

    def read(*args):
        entered.set()
        assert restored.wait(1)
        return {}

    async def restore(*args):
        assert await asyncio.to_thread(entered.wait, 1)
        restored.set()

    monkeypatch.setattr(EvolutionService, "get_runtime_context", read)
    monkeypatch.setattr(chat, "_restore_short_term", restore)
    gen = chat.chat_stream(ChatRequest(question="最近咳嗽", session_id="init"), stream_env)
    assert json.loads(await anext(gen))["event"] == "start"
    assert not entered.is_set()
    assert json.loads(await anext(gen))["event"] == "agent_questionnaire"
    assert restored.is_set()
    await gen.aclose()
    assert_released("init")


async def test_session_progress_sanitizes_legacy_history_for_users(monkeypatch):
    from mediZJ.api.models.session import SessionDetail, SessionTurn
    from mediZJ.api.routers import sessions

    events = [
        {"event": "agent_thinking", "data": {"data": {"phase": "decompose", "content": "草稿"}}},
        {"event": "agent_tool_step", "data": {"data": {
            "tool_name": "search_knowledge", "arguments": "草稿", "success": False,
        }}},
        {"event": "thinking_progress", "data": {"stage": "unavailable", "extra": "草稿"}},
        {"event": "thinking_progress", "data": {"stage": "草稿"}},
        {"event": "agent_thinking", "data": {"data": None}},
    ]
    def load(*args):
        return SessionDetail(
            session_id="replay", agent_events=events,
            turns=[SessionTurn(assistant_message={"content": "正文", "agent_events": events})],
        )
    monkeypatch.setattr(sessions, "get_session_detail", load)
    public = await sessions.get_session("replay", {"role": "user", "user_id": "fixture"})
    assert "草稿" not in public.model_dump_json()
    assert public.turns[0].assistant_message["agent_events"] == public.agent_events
    assert [x["data"]["stage"] for x in public.agent_events] == ["decompose", "unavailable"]
    admin = await sessions.get_session("replay", {"role": "admin", "user_id": "fixture"})
    assert admin.agent_events == events


async def test_public_general_turn_skips_experiences_and_keeps_code(stream_env, monkeypatch):
    from unittest.mock import Mock

    read = Mock(side_effect=AssertionError("通用问答不应读取医疗经验"))
    monkeypatch.setattr(chat, "_read_experiences", read)
    code = "<!--注释-->\n<div>abc</div>"

    async def run(self, *args, **kwargs):
        self.emit(Event(EventType.THINKING_PROGRESS, "intent_classifier", {"stage": "analyze"}))
        self.emit(Event(EventType.INTENT_CLASSIFIED, "intent_classifier", {"intent": "others"}))
        for token in ("<!-", "-注释-->\n<div>", "abc</div>"):
            self.emit(Event(EventType.AGENT_CONTENT_DELTA, "lead", {"token": token, "is_final": True}))
        return {"answer": code, "intent": "others"}

    monkeypatch.setattr(ImmediateCoordinator, "run_graph", run)
    req = ChatRequest(question="请用 HTML 举例", session_id="code", context={"language": "zh"})
    rows = [json.loads(line) async for line in chat.chat_stream(req, stream_env)]
    read.assert_not_called()
    assert [r["data"]["stage"] for r in rows if r["event"] == "thinking_progress"] == ["analyze", "chat"]
    assert "".join(r["data"]["data"]["token"] for r in rows if r["event"] == "agent_content_delta") == code
    assert rows[-1]["event"] == "done" and rows[-1]["data"]["answer"] == code
    assert_released("code")


def test_general_turn_has_sqlite_history_but_no_medical_index(monkeypatch):
    from unittest.mock import Mock
    from mediZJ.evolution import EvolutionService

    db = Mock()
    db.get_turn_count.return_value = 0
    db.save_turn.return_value = {"assistant_message_id": "42"}
    vectors = Mock()
    service = Mock()
    monkeypatch.setattr(chat, "_session_db", db)
    monkeypatch.setattr(chat, "_get_session_vectors", vectors)
    monkeypatch.setattr(EvolutionService, "__init__", service)
    saved = chat._persist_session_turn(
        "math", ChatRequest(question="24×17"), {"intent": "others", "answer": "408"},
        [{"event": "thinking_progress", "data": {"stage": "chat"}}],
    )
    assert saved == {"assistant_message_id": "42"}
    db.save_turn.assert_called_once()
    assert db.save_turn.call_args.kwargs["assistant_msg"]["content"] == "408"
    vectors.assert_not_called()
    service.assert_not_called()


def test_model_warmup_does_not_create_knowledge_base(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from mediZJ.api import main
    from mediZJ.memory import embedding
    from mediZJ.knowledge import milvus_kb

    load = Mock()
    kb = Mock()
    monkeypatch.setattr(main, "_PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(embedding, "load_embedding_model", load)
    monkeypatch.setattr(milvus_kb, "MedicalKnowledgeBase", kb)
    main._warm_chat_models()
    load.assert_called_once_with()
    kb.assert_not_called()
    path = tmp_path / "mediZJ/knowledge/data/milvus_lite.db"
    path.parent.mkdir(parents=True)
    path.touch()
    main._warm_chat_models()
    kb.assert_called_once_with()
    load.side_effect = OSError("missing local model")
    main._warm_chat_models()
    kb.assert_called_once_with()


async def test_per_turn_effort_flows_through_both_endpoints(stream_env, monkeypatch):
    received = []

    class Probe(ImmediateCoordinator):
        def __init__(self, event_callback=None, **kwargs):
            super().__init__(event_callback, **kwargs)
            received.append(kwargs["reasoning_effort"])

        async def process(self, question, context, session_id):
            return {"answer": "完整回答", "session_id": session_id}

        async def run_graph(self, *args, **kwargs):
            return {"answer": "完整回答", "trace_id": "private-trace", "usage": {"total_tokens": 10}}

    monkeypatch.setattr(chat, "SwarmCoordinator", Probe)
    await chat.chat_non_stream(ChatRequest(question="普通对话", reasoning_effort="low"))
    gen = chat.chat_stream(ChatRequest(question="继续", reasoning_effort="xhigh"), stream_env)
    rows = [json.loads(line) async for line in gen]
    assert rows[-1]["data"]["answer"] == "完整回答"
    assert "trace_id" not in str(rows) and "total_tokens" not in str(rows)
    await chat.chat_non_stream(ChatRequest(question="你好", reasoning_effort="auto"))
    gen = chat.chat_stream(ChatRequest(question="服用布洛芬有哪些注意事项", reasoning_effort="auto"), stream_env)
    assert [json.loads(line) async for line in gen][-1]["event"] == "done"
    await chat.chat_non_stream(ChatRequest(question="新对话"))
    gen = chat.chat_stream(ChatRequest(question="服用布洛芬有哪些注意事项"), stream_env)
    assert [json.loads(line) async for line in gen][-1]["event"] == "done"
    await chat.chat_non_stream(ChatRequest(question="你好"))
    gen = chat.chat_stream(ChatRequest(question="怎样改善睡眠质量"), stream_env)
    assert [json.loads(line) async for line in gen][-1]["event"] == "done"
    assert received == ["low", "xhigh", "none", "high", "low", "low", "none", "none"]
    assert ChatRequest(question="默认").reasoning_effort == "low"
    for invalid in ("unlimited", "HIGH", 1, [], {"value": "high"}):
        with pytest.raises(ValueError):
            ChatRequest(question="拒绝", reasoning_effort=invalid)


@pytest.mark.parametrize("initial", [True, False])
async def test_urgent_alert_precedes_long_work_or_questionnaire_resume(stream_env, initial):
    from mediZJ.api.services.chat_progress import public_replay
    from mediZJ.swarm.turn_policy import WARNING

    sid = "urgent-entry" if initial else "urgent-followup"
    request = ChatRequest(question="现在胸痛" if initial else "我的问题", session_id=sid, user_id="fixture")
    gen = chat.chat_stream(request, stream_env)
    try:
        rows = [json.loads(await anext(gen))]
        if initial:
            rows.append(json.loads(await anext(gen)))
            assert rows[-1] == {"event": "immediate_warning", "data": {"message": WARNING}}
        item = json.loads(await anext(gen))
        assert item["event"] == "agent_questionnaire"
        rows.append(item)
        req = AnswerRequest(session_id=sid, questionnaire_id="form-one", answers={"q0": "胸痛"})
        assert (await submit_answer(req, {"user_id": "fixture"})).success
        rows.extend([json.loads(line) async for line in gen])
        events = [row["event"] for row in rows]
        assert events.count("immediate_warning") == 1
        assert events.index("immediate_warning") < events.index("agent_content_delta")
        assert public_replay([{"event": "immediate_warning", "data": {"message": "private"}}]) == [
            {"event": "immediate_warning", "data": {"message": WARNING}}
        ]
    finally:
        await gen.aclose()
    assert_released(sid)


async def test_non_stream_persists_without_waiting_for_remote_memory(stream_env, monkeypatch):
    sid = "background-memory"
    release = asyncio.Event()
    pending = asyncio.create_task(release.wait())
    saved = []

    class Probe(ImmediateCoordinator):
        def __init__(self, event_callback=None, **kwargs):
            super().__init__(event_callback)

        async def process(self, question, context, session_id):
            return {"answer": "已核对的正文", "session_id": session_id, "_ltm_save_task": pending}

    def persist(session_id, request, result, events):
        saved.append((session_id, result["answer"], "_ltm_save_task" in result))
        return {"assistant_message_id": "saved-turn"}

    monkeypatch.setattr(chat, "SwarmCoordinator", Probe)
    monkeypatch.setattr(chat, "_persist_session_turn", persist)
    try:
        result = await asyncio.wait_for(
            chat.chat_non_stream(ChatRequest(question="测试", session_id=sid)), timeout=1,
        )
        assert result.assistant_message_id == "saved-turn"
        assert saved == [(sid, "已核对的正文", False)]
        assert not pending.done()
        assert_released(sid)
    finally:
        release.set()
        await asyncio.gather(pending, return_exceptions=True)
    assert not pending.cancelled()


async def test_heartbeat_disconnect_releases_pending_questionnaire(stream_env, monkeypatch):
    from mediZJ.api.services import chat_response
    from mediZJ.api.routers.chat import chat_stream_endpoint

    monkeypatch.setattr(chat_response, "_HEARTBEAT_SECONDS", 0.02)
    sid = "disconnect-form"
    response = await chat_stream_endpoint(
        ChatRequest(question="测试", session_id=sid), stream_env, {"role": "user", "user_id": "fixture"},
    )
    events = []

    async def send(frame):
        body = frame.get("body")
        if body == b"\n" and "agent_questionnaire" in events:
            raise OSError("disconnected")
        if body and body.strip():
            events.append(json.loads(body)["event"])

    with pytest.raises(OSError):
        await asyncio.wait_for(response.stream_response(send), 1)
    assert events == ["start", "agent_questionnaire"]
    assert_released(sid)
