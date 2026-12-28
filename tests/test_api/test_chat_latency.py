"""对话首字路径的工作量与降级边界，不依赖真实模型或网络耗时。"""

import asyncio
import json
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.api.models.chat import ChatRequest
from mediZJ.api.services import chat_service as chat
from mediZJ.lgraph.decompose_rules import first_turn_education, try_rule_decompose
from mediZJ.lgraph.supervisor_graph import retrieve_memories_with_intent_gate
from mediZJ.lgraph.tool_executor import _model_tool_result, make_tool_execution_node
from mediZJ.memory import short_term


@pytest.fixture
def history_db(monkeypatch):
    monkeypatch.setattr(short_term.ShortTermMemory, "_instance", None)
    monkeypatch.setattr(short_term, "ENTROPY_ENABLED", False)
    db = Mock()
    db.get_recent_turns.return_value = [
        {"role": "user", "content": "上一轮"},
        {"role": "assistant", "content": "上一次回答"},
    ]
    monkeypatch.setattr(chat, "_session_db", db)
    return db


@pytest.mark.parametrize("question,medical", [("你好", False), ("最近咳嗽", True)])
async def test_generated_session_never_restores_but_keeps_medical_experiences(
    monkeypatch, question, medical,
):
    restore = AsyncMock()
    read = Mock(return_value={"verified_experiences": "已验证"})
    monkeypatch.setattr(chat, "_restore_short_term", restore)
    monkeypatch.setattr(chat, "_read_experiences", read)
    request = ChatRequest(question=question, user_id="alice")
    context = await chat._prepare_context(request, "new-session")
    restore.assert_not_awaited()
    if medical:
        read.assert_called_once_with(request)
        assert context["verified_experiences"] == "已验证"
    else:
        read.assert_not_called()


async def test_cold_and_expired_history_restore_once_per_cache_miss(history_db):
    memory = short_term.ShortTermMemory(storage_type="memory", ttl_seconds=60)
    request = ChatRequest(session_id="existing", user_id="alice", question="继续")
    memory.create_session("existing")  # 空对象不等于已有会话内容
    await chat._prepare_context(request, "existing")
    await chat._prepare_context(request, "existing")
    history_db.get_recent_turns.assert_called_once_with("existing", "alice", None)
    assert await memory.get_recent_messages("existing") == history_db.get_recent_turns.return_value
    memory.get_session("existing").last_updated -= timedelta(minutes=2)
    history_db.get_recent_turns.reset_mock()
    history_db.get_recent_turns.return_value = []
    await chat._prepare_context(request, "existing")
    history_db.get_recent_turns.assert_called_once_with("existing", "alice", None)
    assert not await memory.has_working_messages("existing")


@pytest.mark.parametrize("hot", [True, False])
async def test_redis_hit_or_concurrent_refill_never_overwrites_working_memory(
    history_db, monkeypatch, hot,
):
    redis = Mock()
    redis.exists.side_effect = [True] if hot else [False, True]
    monkeypatch.setattr(short_term.ShortTermMemory, "_new_redis_client", lambda *args: redis)
    memory = short_term.ShortTermMemory(storage_type="redis")
    await chat._restore_short_term("existing", "alice")
    if hot:
        history_db.get_recent_turns.assert_not_called()
    else:
        history_db.get_recent_turns.assert_called_once_with("existing", "alice", None)
    redis.exists.assert_called_with(memory._wm_key("existing"))
    memory._write_script.assert_not_called()


async def test_only_model_message_deduplicates_evidence_and_full_citations_survive():
    text = "完整证据" * 80
    ref = {"index": 1, "doc_id": "a", "source": "库", "content": text, "snippet": text[:200] + "..."}
    result = {"answer": f"[1] {text}", "references": [ref], "total_found": 1}
    original = deepcopy(result)
    registry = Mock()
    registry.execute = AsyncMock(return_value=result)
    node = make_tool_execution_node(registry, max_tool_calls=1)
    call = {"id": "kb", "function": {"name": "search_knowledge", "arguments": {"query": "测试"}}}
    out = await node({"agent_id": "consultation_agent", "messages": [{"tool_calls": [call]}]})
    registry.execute.assert_awaited_once_with("search_knowledge", query="测试")
    assert out["references"] == original["references"]
    assert result == original
    message, = out["messages"]
    assert message["tool_call_id"] == "kb" and out["tool_call_count"] == 1
    assert json.loads(message["content"]) == {
        **original, "references": [{"index": 1, "doc_id": "a", "source": "库"}],
    }


def test_unrepresented_evidence_and_other_tools_are_preserved():
    refs = [
        {"content": "证据甲", "snippet": "独立批注"},
        {"content": "证据乙", "snippet": "乙的摘要"},
        {"content": None}, "旧格式",
    ]
    result = {"answer": "证据甲", "references": refs}
    expected = [{"snippet": "独立批注"}, *deepcopy(refs[1:])]
    assert _model_tool_result("search_knowledge", result)["references"] == expected
    assert _model_tool_result("other_tool", result) == result
    for empty in (None, {}, {"answer": "", "references": refs}, {"answer": "证据甲", "references": {}}):
        assert _model_tool_result("search_knowledge", empty) == empty


@pytest.mark.parametrize("value,budget", [
    (None, 1.5), ("0.4", 0.4), ("0", 0), ("-1", 0),
    ("bad", 1.5), ("nan", 1.5), ("inf", 1.5),
])
async def test_chat_budget_controls_only_similar_cases(monkeypatch, value, budget):
    if value is None:
        monkeypatch.delenv("MEM0_CHAT_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("MEM0_CHAT_TIMEOUT_SECONDS", value)
    history = [{"role": "user", "content": "前一轮"}]
    hits = [{"content": "相似会话"}]
    coordinator = SimpleNamespace(short_term_memory=AsyncMock(), long_term_memory=AsyncMock())
    coordinator.short_term_memory.get_recent_messages.return_value = history
    search = coordinator.long_term_memory.search_similar_sessions
    search.return_value = hits
    result = await retrieve_memories_with_intent_gate(coordinator, "session", "最近咳嗽")
    assert result["recent_history"] == history
    assert result["skip_long_term_retrieval"] is (budget == 0)
    if budget:
        search.assert_awaited_once_with(query="最近咳嗽", limit=3, timeout_seconds=budget)
        assert result["similar_memories"] == hits
    else:
        search.assert_not_awaited()
        assert result["similar_memories"] == []


async def test_memory_failure_preserves_history_but_cancellation_propagates(monkeypatch):
    monkeypatch.setenv("MEM0_CHAT_TIMEOUT_SECONDS", "0.5")
    coordinator = SimpleNamespace(short_term_memory=AsyncMock(), long_term_memory=AsyncMock())
    history = [{"role": "assistant", "content": "上一轮答复"}]
    coordinator.short_term_memory.get_recent_messages.return_value = history
    coordinator.long_term_memory.search_similar_sessions.side_effect = [
        asyncio.TimeoutError(), asyncio.CancelledError(),
    ]
    result = await retrieve_memories_with_intent_gate(coordinator, "session", "最近咳嗽")
    assert result["similar_memories"] == [] and result["recent_history"] == history
    with pytest.raises(asyncio.CancelledError):
        await retrieve_memories_with_intent_gate(coordinator, "session", "最近咳嗽")


@pytest.mark.parametrize("mode", ["auto", "off"])
async def test_independent_education_skips_remote_search_for_local_preferences(monkeypatch, mode):
    monkeypatch.setenv("MEM0_CHAT_TIMEOUT_SECONDS", "1")
    context = {"search_mode": mode, "verified_experiences": "已验证"}
    state = {"intent": "medical", "question": "怎样改善睡眠质量", "context": context}
    assert first_turn_education(state) == "sleep"
    assert try_rule_decompose(state)[0]["type"] == "education"
    coordinator = SimpleNamespace(short_term_memory=AsyncMock(), long_term_memory=AsyncMock())
    coordinator.short_term_memory.get_recent_messages.return_value = []
    result = await retrieve_memories_with_intent_gate(
        coordinator, "session", state["question"], state=state,
    )
    assert result["skip_long_term_retrieval"]
    coordinator.long_term_memory.search_similar_sessions.assert_not_awaited()


@pytest.mark.parametrize("context", [
    {"search_mode": "web"}, {"search_mode": "papers"}, {"search_mode": "unknown"},
    {"search_mode": "off", "has_images": True}, {"search_mode": "off", "triage_task_id": "t"},
    {"search_mode": "off", "lookup_sources": [{"doc_id": "d"}]},
])
def test_explicit_lookup_or_extra_context_prevents_education_shortcut(context):
    state = {"intent": "medical", "question": "怎样改善睡眠质量", "context": context}
    assert first_turn_education(state) is None
    assert try_rule_decompose(state) is None


def test_indexing_reads_only_owner_scoped_metadata(tmp_path, monkeypatch):
    from mediZJ.memory.session_db import SessionDB

    monkeypatch.setattr(SessionDB, "_instance", None)
    db = SessionDB(str(tmp_path / "test.db"))
    try:
        for index in range(2):
            db.save_turn("s", index, {"content": f"问题{index}"}, {
                "content": "回答", "agent_events": [{"event": "test", "data": "x" * 512}],
                "total_tokens": 3, "mode": "swarm",
            }, user_id="patient")
        queries = []
        db._get_conn().set_trace_callback(queries.append)
        metadata = db.get_index_metadata("s", "patient")
        assert metadata["first_question"] == "问题0" and metadata["mode"] == "swarm"
        assert metadata["turn_count"] == 2 and metadata["total_tokens"] == 6
        assert not db.get_index_metadata("s", "another")
        assert not db.get_index_metadata("missing", "patient")
        assert all("messages" not in sql.lower() for sql in queries)
    finally:
        SessionDB.reset()
