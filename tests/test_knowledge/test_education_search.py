"""公共科普预取及原始文档缓存。所有检索、模型和索引写入均使用进程内替身。"""

import asyncio
import json
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.core import education_search
from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase
from mediZJ.lgraph.agent_subgraph import build_agent_subgraph
from mediZJ.lgraph.tool_executor import make_tool_execution_node
from mediZJ.lgraph.tool_registry import ToolRegistry, VisibleTool, prefetch_education
from tests.test_lgraph.test_worker_context import _FakeWorker


QUESTION = "怎样改善睡眠质量"
STATE = {"question": QUESTION, "intent": "medical", "recent_history": []}
WORKER = SimpleNamespace(agent_id="consultation_agent", default_skill="search-knowledge")


def registry_with(search):
    registry = ToolRegistry()
    registry.register(VisibleTool(
        func=search, name="search_knowledge", description="检索", parameters=[],
        visible_in=[WORKER.default_skill], skill_instructions="按问题检索",
    ))
    return registry


def tool_state(question=QUESTION):
    call = {"id": "call_knowledge", "function": {
        "name": "search_knowledge", "arguments": {"query": question},
    }}
    return {
        "agent_id": WORKER.agent_id, "active_skill": WORKER.default_skill,
        "subtask_id": "rule", "subtask_type": "education", "question": question,
        "messages": [{"tool_calls": [call]}],
    }


@pytest.fixture
def kb():
    instance = object.__new__(MedicalKnowledgeBase)
    instance._client_lock = RLock()
    instance.collection_name = "test"
    instance.embedding_model = Mock()
    instance.entity_index = Mock()
    instance.entity_index.search.return_value = {}
    instance.milvus_client = Mock()
    instance.milvus_client.insert.return_value = {"ids": [2]}
    instance._document_rows = Mock(return_value=[{}])
    instance.get_document_chunks = Mock(return_value=[
        {"milvus_id": 1, "chunk_id": 0, "content": "原始证据", "metadata": {"doc_id": "d"}},
    ])
    instance._hybrid_search = Mock(return_value=([{
        "id": 1, "distance": 0.02, "entity": {"doc_id": "d", "text": "原始证据"},
    }], None))
    instance._create_collection = Mock()
    return instance


async def test_prefetch_overlaps_work_and_preserves_worker_events_and_usage():
    release = asyncio.Event()

    async def lookup(query):
        assert education_search.public_query.get() == query
        await release.wait()
        return {"answer": "[3] 原始证据", "references": [{"doc_id": "d", "index": 3}]}

    search = AsyncMock(side_effect=lookup)
    registry = registry_with(search)
    worker = _FakeWorker(default_skill=WORKER.default_skill)
    await prefetch_education(registry, STATE, worker)
    await prefetch_education(registry, STATE, worker)
    assert education_search.public_query.get() is None
    search.assert_awaited_once_with(query=QUESTION)
    release.set()
    events = []
    graph = build_agent_subgraph(worker, registry, max_tool_calls=1, on_tool_step=lambda **kw: events.append(kw))
    result = await graph.ainvoke({**tool_state(), "messages": []})
    assert result["references"] == [{"index": 3, "doc_id": "d"}]
    assert result["tool_call_count"] == 1
    assert len(events) == 1 and events[0]["hit_count"] == 1 and events[0]["success"]
    assert len(worker.llm_client.calls) == 1
    search.assert_awaited_once()


@pytest.mark.parametrize("extra", [
    {"recent_history": None}, {"recent_history": [{"content": "上一轮"}]},
    {"question": "我服药后睡不着"}, {"question": "如何学习编程"},
    {"context": {"has_images": True}}, {"task_id": "abc"}, {"safety_flags": ["urgent"]},
    {"clarify_round": 1}, {"context": {"search_mode": "web"}}, {"intent": "others"},
])
async def test_private_or_ambiguous_requests_are_never_prefetched(extra):
    search = AsyncMock()
    await prefetch_education(registry_with(search), {**STATE, **extra}, WORKER)
    search.assert_not_awaited()


async def test_visibility_checked_before_and_after_prefetch():
    search = AsyncMock(return_value={"references": [{"doc_id": "d", "index": 1}]})
    registry = registry_with(search)
    tool = registry.get("search_knowledge")
    tool.allowed_agents = ["lead_agent"]
    await prefetch_education(registry, STATE, WORKER)
    search.assert_not_awaited()
    tool.allowed_agents = None
    await prefetch_education(registry, STATE, WORKER)
    tool.allowed_agents = []
    result = await make_tool_execution_node(registry, max_tool_calls=1)(tool_state())
    assert result["tool_call_count"] == 0 and result["references"] == []
    assert json.loads(result["messages"][0]["content"])["success"] is False
    search.assert_awaited_once()


async def test_failure_consumed_once_and_cancellation_propagates():
    search = AsyncMock(side_effect=[RuntimeError("offline"), asyncio.CancelledError()])
    registry = registry_with(search)
    node = make_tool_execution_node(registry, max_tool_calls=1)
    await prefetch_education(registry, STATE, WORKER)
    failed = await node(tool_state())
    assert not json.loads(failed["messages"][0]["content"])["success"]
    search.assert_awaited_once()
    await prefetch_education(registry, STATE, WORKER)
    with pytest.raises(asyncio.CancelledError):
        await node(tool_state())
    assert search.await_count == 2 and education_search.public_query.get() is None


async def test_cancelled_supervisor_stops_unconsumed_lookup():
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def search(query):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def supervise():
        await prefetch_education(registry_with(search), STATE, WORKER)
        await asyncio.Event().wait()

    owner = asyncio.create_task(supervise())
    await asyncio.wait_for(started.wait(), 1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    await asyncio.wait_for(stopped.wait(), 1)


async def test_supervisor_overlaps_reading_experiences_without_a_second_search():
    from mediZJ.lgraph.supervisor_graph import build_supervisor_graph
    from tests.test_lgraph.test_decompose_shortcut import _make_coordinator

    coordinator = _make_coordinator()
    coordinator.short_term_memory.get_recent_messages.return_value = []
    coordinator.short_term_memory.clear_session = Mock()
    worker = _FakeWorker(default_skill=WORKER.default_skill)
    coordinator.get_worker = lambda _id: worker
    stages = []
    done = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def search(query):
        stages.append("search")
        await asyncio.wait_for(done.wait(), 1)
        stages.append("ready")
        return {"references": []}

    def read_experiences():
        stages.append("read")
        loop.call_soon_threadsafe(done.set)
        return {"verified_experiences": "通用建议"}

    coordinator.experience_reader = read_experiences
    graph = build_supervisor_graph(coordinator, tool_registry=registry_with(search))
    result = await graph.ainvoke({"question": QUESTION, "session_id": "education"})
    assert result["final_answer"] == "最终回答"
    assert stages == ["search", "read", "ready"]


async def _public_read(kb, question=QUESTION, **kwargs):
    async def search(query):
        documents = await asyncio.to_thread(kb.search, query, **kwargs)
        return {"documents": documents}

    registry = registry_with(search)
    await prefetch_education(registry, {**STATE, "question": question}, WORKER)
    return (await registry.execute_education(question))["documents"]


async def test_single_search_across_registries_and_independent_copies(kb):
    docs = await asyncio.gather(*(_public_read(kb) for _ in range(8)))
    kb._hybrid_search.assert_called_once()
    docs[0][0]["metadata"]["doc_id"] = "改动"
    assert docs[1][0]["metadata"]["doc_id"] == "d"
    assert (await _public_read(kb))[0]["metadata"]["doc_id"] == "d"
    kb._hybrid_search.assert_called_once()
    # 普通调用即使问题相同也不读写公共缓存。
    kb.search(QUESTION)
    kb.search("私密输入")
    kb.search("私密输入")
    assert kb._hybrid_search.call_count == 4
    assert len(kb._education_cache._entries) == 1


async def test_exact_query_parameters_lru_and_expiry(kb, monkeypatch):
    clock = Mock(return_value=10)
    monkeypatch.setattr(education_search, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(education_search.EducationSearchCache, "max_entries", 2)
    await _public_read(kb)
    await _public_read(kb, top_k=1)
    await _public_read(kb)
    await _public_read(kb, filter_type="a")
    await _public_read(kb, top_k=1)
    await _public_read(kb, min_relevance=0.3)
    await _public_read(kb, question="什么是高血压", min_relevance=0.3)
    assert kb._hybrid_search.call_count == 6 and len(kb._education_cache._entries) == 2
    clock.return_value += kb._education_cache.ttl_seconds
    await _public_read(kb, question="什么是高血压", min_relevance=0.3)
    assert kb._hybrid_search.call_count == 7


async def test_oversize_and_failures_are_not_cached(kb, monkeypatch):
    monkeypatch.setattr(education_search.EducationSearchCache, "max_entry_bytes", 1)
    kb._hybrid_search.side_effect = RuntimeError()
    search = registry_with(kb.search)
    await prefetch_education(search, STATE, WORKER)
    assert not (await search.execute_education(QUESTION))["success"]
    kb._hybrid_search.side_effect = None
    await _public_read(kb)
    await _public_read(kb)
    assert kb._hybrid_search.call_count == 3 and not kb._education_cache._entries


@pytest.mark.parametrize("change", ["insert", "update", "delete", "rebuild"])
async def test_write_invalidates_cached_documents_and_already_prefetched_result(kb, change):
    await _public_read(kb)
    search = AsyncMock(side_effect=[{"answer": "已过期"}, {"answer": "新版本"}])
    registry = registry_with(search)
    await prefetch_education(registry, STATE, WORKER)
    if change == "insert":
        kb.add_documents([{"id": "d", "content": "新增"}])
    elif change == "update":
        kb.update_document("d", "改动", {})
    elif change == "delete":
        kb.delete_document("d")
    else:
        kb.delete_collection()
    assert (await registry.execute_education(QUESTION))["answer"] == "新版本"
    await _public_read(kb)
    assert kb._hybrid_search.call_count == 2
