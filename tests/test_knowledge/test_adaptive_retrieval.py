"""使用实际的请求级工具注册表。知识库只返回合成资料，无模型或外部服务。"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from mediZJ.core.education_search import invalidate_index, public_query
from mediZJ.knowledge import adaptive
from mediZJ.knowledge.adaptive import add_source
from mediZJ.lgraph.tool_executor import _model_tool_result
from mediZJ.lgraph.tool_registry import ToolRegistry


def record(*docs):
    return {
        "answer": "原格式",
        "references": [
            {"doc_id": key, "index": i, "content": text, "source": "测试库"}
            for i, (key, text) in enumerate(docs, 1)
        ],
    }


def registry(search, *, enabled=True, tool="search_knowledge"):
    reg = ToolRegistry(adaptive=enabled)
    reg.register_base_tool(tool, search, "测试知识库", parameters=[])
    return reg


async def test_classic_result_unchanged_and_no_supplement():
    result = record()
    search = AsyncMock(return_value=result)
    reg = registry(search, enabled=False)
    assert await reg.execute("search_knowledge", query="儿童哮喘运动") is result
    search.assert_awaited_once_with(query="儿童哮喘运动")


@pytest.mark.parametrize("tool", ["search_knowledge", "clinical_guideline"])
async def test_covered_query_one_lookup_per_request_and_revision(tool):
    async def find(**kwargs):
        await asyncio.sleep(0)
        return record(("d", "高血压饮食的依据。"))

    search = AsyncMock(side_effect=find)
    reg = registry(search, tool=tool)
    a, b = await asyncio.gather(
        *(reg.execute(tool, query="高血压饮食") for _ in range(2))
    )
    assert a == b and search.await_count == 1
    assert a["evidence_status"] == "retrieved"
    a["references"][0]["index"] = 77
    assert b["references"][0]["index"] == 1
    payload = _model_tool_result(tool, b)
    assert payload == {
        "answer": b["answer"],
        "total_found": 1,
        "evidence_status": "retrieved",
    }
    assert (
        "[1]" in payload["answer"]
        and b["references"][0]["content"] in payload["answer"]
    )
    assert b["references"][0]["doc_id"] == "d"
    invalidate_index()
    await reg.execute(tool, query="高血压饮食")
    await registry(search, tool=tool).execute(tool, query="高血压饮食")
    assert search.await_count == 3


async def test_missing_qualifier_one_extra_query_and_unique_numbering():
    seen = []
    first = record(("a", "哮喘的一般说明。"))

    async def find(query, max_results):
        seen.append((query, public_query.get()))
        if len(seen) == 1:
            return first
        return record(("a", "哮喘的一般说明。"), ("b", "儿童哮喘运动的特殊要求。"))

    question = "儿童哮喘运动"
    token = public_query.set(question)
    reg = registry(find)
    try:
        result = await reg.execute("search_knowledge", query=question)
        assert public_query.get() == question
    finally:
        public_query.reset(token)
    assert len(seen) == 2 and seen[0] == (question, question)
    assert question in seen[1][0] and seen[1][0] != question and seen[1][1] is None
    assert reg.adaptive.followup_reason == "missing"
    assert result["evidence_status"] == "retrieved"
    assert [(r["index"], r["doc_id"]) for r in result["references"]] == [
        (1, "a"),
        (2, "b"),
    ]
    assert "[2]" in result["answer"] and len(first["references"]) == 1


@pytest.mark.parametrize("failure", ["error", "exception", "timeout"])
async def test_failure_keeps_first_evidence_and_never_loops(failure, monkeypatch):
    monkeypatch.setattr(adaptive, "_SUPPLEMENT_TIMEOUT", 0.01)

    async def find(query, **kwargs):
        if query == "儿童哮喘运动":
            return record(("a", "成人哮喘。"))
        if failure == "error":
            return {"error": "internal", "success": False}
        if failure == "timeout":
            await asyncio.sleep(1)
        raise ValueError("internal")

    search = AsyncMock(side_effect=find)
    reg = registry(search)
    result = await reg.execute("search_knowledge", query="儿童哮喘运动")
    assert result["evidence_status"] == "missing"
    assert result["references"][0]["doc_id"] == "a" and "internal" not in str(result)
    assert search.await_count == 2


async def test_swarm_supplement_only_after_join_and_once_for_all_workers():
    question = "哮喘运动"
    search = AsyncMock(
        side_effect=[
            record(("a", "哮喘运动。")),
            record(("b", "哮喘运动需按人群区分。")),
        ]
    )
    reg = registry(search)
    turn = reg.adaptive
    turn.parallel = True
    a, b = await asyncio.gather(
        *(reg.execute("search_knowledge", query=question) for _ in range(2))
    )
    assert a == b and search.await_count == 1
    refs = {}
    add_source(refs, a["references"][0])
    add_source(refs, {"doc_id": "a", "content": "同篇不同段。"})
    assert (
        "哮喘运动。" in refs["a"]["content"] and "同篇不同段。" in refs["a"]["content"]
    )
    answers = ["哮喘推荐运动。", "哮喘不推荐运动。"]
    assert await turn.complete_swarm(question, refs, answers) == "conflict"
    await turn.complete_swarm(question, refs, answers)
    assert list(refs) == ["a", "b"] and search.await_count == 2
    assert turn.followup_reason == "conflict"


async def test_no_extra_skill_authorization_and_failed_first_lookup():
    search = AsyncMock(return_value={"success": False, "error": "failed"})
    reg = registry(search)
    assert await reg.adaptive.complete_swarm("儿童哮喘运动", {}, []) == "missing"
    search.assert_not_awaited()
    assert (await reg.execute("search_knowledge", query="儿童哮喘运动"))[
        "error"
    ] == "failed"
    await reg.adaptive.complete_swarm("儿童哮喘运动", {}, [])
    assert search.await_count == 1
    assert (await reg.execute("search_knowledge", query="哮喘", max_results=-1))[
        "success"
    ] is False


async def test_cancel_during_supplement_propagates():
    started = asyncio.Event()

    async def find(**kwargs):
        if not started.is_set():
            started.set()
            return record()
        await asyncio.Event().wait()

    reg = registry(find)
    task = asyncio.create_task(reg.execute("search_knowledge", query="儿童哮喘运动"))
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_original_question_preserves_patient_group_when_tool_shortens_query():
    search = AsyncMock(
        side_effect=[
            record(("a", "成人哮喘运动。")),
            record(("b", "儿童哮喘运动。")),
        ]
    )
    reg = registry(search)
    reg.adaptive.question = "儿童哮喘运动"
    result = await reg.execute("search_knowledge", query="哮喘")
    assert "儿童" in search.call_args.kwargs["query"]
    assert result["total_found"] == 2


async def test_index_changed_during_supplement_never_merges_two_versions():
    async def find(query, **kwargs):
        if query == "儿童哮喘运动":
            return record(("a", "哮喘运动。"))
        invalidate_index()
        return record(("a", "儿童哮喘运动。"))

    result = await registry(find).execute("search_knowledge", query="儿童哮喘运动")
    assert not result["references"] and result["evidence_status"] == "missing"


async def test_inflight_lookups_are_shared_through_waiter_cancellation():
    started, ready = asyncio.Event(), asyncio.Event()

    async def find(**kwargs):
        started.set()
        await ready.wait()
        return record(("a", "哮喘运动。"))

    search = AsyncMock(side_effect=find)
    reg = registry(search)
    reg.adaptive.parallel = True
    first = asyncio.create_task(reg.execute("search_knowledge", query="哮喘运动"))
    await asyncio.wait_for(started.wait(), timeout=1)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    ready.set()
    assert (await reg.execute("search_knowledge", query="哮喘运动"))["total_found"] == 1
    assert search.await_count == 1


async def test_extra_lookups_do_not_queue_behind_a_busy_milvus_client():
    import threading
    from types import SimpleNamespace
    from mediZJ.knowledge.milvus_kb import _serialized

    db = SimpleNamespace(_client_lock=threading.RLock())

    @_serialized
    def more(self):
        raise AssertionError("补检不能绕过已有读写锁")

    async def find(query, **kwargs):
        if query == "儿童哮喘运动":
            return record(("a", "成人哮喘运动。"))
        return await asyncio.to_thread(more, db)

    with db._client_lock:
        result = await asyncio.wait_for(
            registry(find).execute("search_knowledge", query="儿童哮喘运动"), timeout=1
        )
    assert result["references"][0]["doc_id"] == "a"
    assert result["evidence_status"] == "missing"


async def test_real_wait_budget_does_not_require_the_second_search_to_finish():
    cancelled = asyncio.Event()

    async def find(query, **kwargs):
        if query == "儿童哮喘运动":
            return record(("first", "成人哮喘运动。"))
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    assert 0 < adaptive._SUPPLEMENT_TIMEOUT <= 0.12
    response = await asyncio.wait_for(
        registry(find).execute("search_knowledge", query="儿童哮喘运动"), 1.0
    )
    assert cancelled.is_set()
    assert response["evidence_status"] == "missing"
    assert response["references"][0]["doc_id"] == "first"


async def test_limit_large_sources_and_keep_original_reference_numbers_consistent():
    search = AsyncMock(
        side_effect=[
            record(*[(f"source{i}", "成人哮喘运动。") for i in range(4)]),
            record(*[(f"extra{i}", "儿童哮喘运动。") for i in range(5)]),
        ]
    )
    r = await registry(search).execute("search_knowledge", query="儿童哮喘运动")
    assert r["total_found"] == 6
    assert [x["index"] for x in r["references"]] == list(range(1, 7))
    assert "儿童哮喘运动" in r["answer"]
    assert all(f"[{x['index']}]" in r["answer"] for x in r["references"])


async def test_multibranch_reserves_a_slot_for_targeted_evidence():
    search = AsyncMock(
        side_effect=[
            record(("a", "成人哮喘运动。")),
            record(("target", "儿童哮喘运动注意事项。")),
        ]
    )
    reg = registry(search)
    reg.adaptive.parallel = True
    await reg.execute("search_knowledge", query="哮喘运动")
    sources = {
        str(i): {"doc_id": str(i), "content": "成人哮喘运动。"} for i in range(8)
    }
    status = await reg.adaptive.complete_swarm("儿童哮喘运动", sources, [])
    assert status == "retrieved"
    assert "target" in sources and len(sources) == 6


@pytest.mark.parametrize("parallel", [False, True])
async def test_sixth_slot_keeps_matching_supplement_even_if_not_first(parallel):
    question = "儿童哮喘运动"
    first = record(*[(str(i), "成人哮喘运动。") for i in range(5)])
    search = AsyncMock(
        side_effect=[
            first,
            record(("other", "一般哮喘运动。"), ("target", "儿童哮喘运动。")),
        ]
    )
    reg = registry(search)
    reg.adaptive.parallel = parallel
    result = await reg.execute("search_knowledge", query=question)
    sources = {r["doc_id"]: r for r in result["references"]}
    if parallel:
        sources["six"] = {"doc_id": "six", "content": "成人哮喘运动。"}
        status = await reg.adaptive.complete_swarm(question, sources, [])
    else:
        status = result["evidence_status"]
        assert "[6]" in result["answer"] and sources["target"]["index"] == 6
    assert list(sources) == ["0", "1", "2", "3", "4", "target"]
    assert status == "retrieved"
    assert search.await_count == 2


async def test_long_query_retains_only_short_intact_sources_without_followup():
    question = "儿童哮喘运动" * 30
    short = "儿童哮喘运动。"
    search = AsyncMock(return_value=record(("a", short), ("b", "甲" * 1601)))
    reg = registry(search)
    reg.adaptive.question = question
    result = await reg.execute("search_knowledge", query=question)
    assert [r["content"] for r in result["references"]] == [short]
    sources = {str(i): {"doc_id": str(i), "content": short} for i in range(7)}
    status = await reg.adaptive.complete_swarm(question, sources, [])
    assert status == "retrieved" and len(sources) == 6
    assert all(r["content"] == short for r in sources.values())
    search.assert_awaited_once()


async def test_followup_targets_missing_independent_code_and_keeps_both_records():
    query = "甲样病和乙样病各用哪个 ICD-10 码？"
    first = record(
        ("first", "甲样病 ICD-10编码：X01"), *[(str(i), "无关。") for i in range(4)]
    )
    extra = record(
        ("other", "其他病 ICD-10编码：X03"), ("second", "乙样病 ICD-10编码：X02")
    )
    search = AsyncMock(side_effect=[first, extra])
    result = await registry(search).execute("search_knowledge", query=query)
    assert result["evidence_status"] == "retrieved"
    assert [r["doc_id"] for r in result["references"]] == [
        "first",
        "0",
        "1",
        "2",
        "3",
        "second",
    ]
    followup = search.await_args.kwargs["query"]
    assert "甲样病" not in followup and "乙样病" in followup and "ICD-10" in followup
