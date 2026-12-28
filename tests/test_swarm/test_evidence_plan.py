"""同一张网页问诊图验证两路本地取证、角色隔离和最终复核。"""

import asyncio
import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.core.llm_client import LLMResponse, ToolCall
from mediZJ.lgraph.agent_subgraph import build_agent_subgraph
from mediZJ.lgraph.evidence_tasks import (
    collect_excerpts,
    evidence_tasks,
    prepare_lookup,
)
from mediZJ.swarm import swarm_coordinator as sc
from mediZJ.swarm.events import EventType
from mediZJ.swarm.intent_classifier import IntentResult

QUESTION = "饮食指南如何用于日常选菜？"
SOURCE = "选菜时记录食材名称和配料。"
POINT = "选菜时记录食材名称[1]。"
DRAFT = POINT + "待核实的额外主张[2]。"


def response(text, reason="stop"):
    return LLMResponse(text, [], reason)


@pytest.fixture
def web(monkeypatch):
    memory = SimpleNamespace(
        storage_type="memory",
        get_recent_messages=AsyncMock(return_value=[]),
        add_message=AsyncMock(),
        clear_session=Mock(),
    )
    monkeypatch.setattr(
        sc, "PersonalProfile", lambda **kw: SimpleNamespace(to_text=lambda: "暂无")
    )
    monkeypatch.setattr(sc, "ShortTermMemory", lambda **kw: memory)
    monkeypatch.setattr(
        sc,
        "LongTermMemory",
        lambda **kw: SimpleNamespace(
            enabled=False,
            search_similar_sessions=AsyncMock(return_value=[]),
        ),
    )
    monkeypatch.setattr(sc, "SessionSummaryManager", Mock)

    def create(adaptive=False, review=True, style="auto"):
        verifier = AsyncMock(
            return_value=response(json.dumps({"decision": "points", "points": [POINT]}))
        )
        client = SimpleNamespace(
            reasoning_effort="low",
            with_reasoning_effort=Mock(
                return_value=SimpleNamespace(chat_with_tools=verifier)
            ),
            chat=AsyncMock(return_value=DRAFT),
            chat_with_tools=AsyncMock(return_value=response(DRAFT)),
            chat_with_tools_stream=AsyncMock(
                side_effect=[response("指南与实践"), response(DRAFT)]
            ),
        )
        coordinator = sc.SwarmCoordinator(
            llm_client=client,
            questionnaire_manager=Mock(),
            review_answers=review,
            adaptive_rag=adaptive,
            answer_style=style,
        )
        coordinator.intent_classifier = SimpleNamespace(
            classify=AsyncMock(return_value=IntentResult("medical", 1.0, "rule"))
        )
        coordinator.lead_agent.assess_and_decompose = AsyncMock(
            side_effect=RoutedNormally
        )
        registry = coordinator._tool_registry
        assert registry is not None
        for name in ("clinical_guideline", "search_knowledge"):
            registry.get(name).func = AsyncMock(
                return_value={
                    "references": [{"index": 1, "doc_id": name, "content": SOURCE}],
                }
            )
        events = []
        graph = coordinator.build_graph(event_callback=events.append, hitl_enabled=True)

        async def run(question=QUESTION, context=None):
            state = coordinator.build_initial_state(
                question, context, "s", datetime.now()
            )
            return await coordinator.run_graph(
                graph, state, {"configurable": {"thread_id": "s"}}
            )

        return SimpleNamespace(
            run=run,
            coordinator=coordinator,
            client=client,
            registry=registry,
            verifier=verifier,
            events=events,
            memory=memory,
        )

    return create


class RoutedNormally(Exception):
    """替换原有 LLM 分解步骤，确保未经授权的路径确实交回该步骤。"""


@pytest.mark.parametrize("adaptive", [False, True])
async def test_only_three_model_calls_with_two_parallel_local_tools(web, adaptive):
    case = web(adaptive)
    entered = set()
    ready = asyncio.Event()
    calls = []

    def fake(name):
        async def lookup(**kwargs):
            entered.add(name)
            calls.append((name, kwargs))
            if len(entered) == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), 1)
            return {
                "references": [
                    {
                        "index": 1,
                        "doc_id": "guide",
                        "content": SOURCE,
                        "type": "clinical_guideline",
                        "filename": "指南.md",
                    },
                    {
                        "index": 2,
                        "doc_id": "extra",
                        "content": "日常饮食指南中的选菜示例。",
                    },
                ]
            }

        return lookup

    for name in ("clinical_guideline", "search_knowledge"):
        case.registry.get(name).func = fake(name)

    result = await case.run()
    assert result["evidence_plan"] is True
    assert result["subtasks"] == evidence_tasks()
    assert entered == {"clinical_guideline", "search_knowledge"}
    assert all(kw == {"query": QUESTION, "max_results": 3} for _, kw in calls[:2])
    assert len(calls) <= (3 if adaptive else 2)
    case.coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
    assert case.client.chat_with_tools_stream.await_count == 2
    case.client.chat.assert_not_awaited()
    case.client.chat_with_tools.assert_not_awaited()
    synth = case.client.chat_with_tools_stream.call_args.kwargs
    assert synth.get("on_content_token") is None and synth["tools"] is None
    prompt = synth["messages"][-1]["content"]
    assert prompt.count(SOURCE) == 1 and "[2]" in prompt
    case.verifier.assert_awaited_once()
    assert case.client.with_reasoning_effort.call_args.args == ("none",)
    assert case.client.reasoning_effort == "low"
    assert result["final_answer"].startswith("- " + POINT)
    assert "待核实" not in result["final_answer"]
    assert [ref["doc_id"] for ref in result["citations"]] == ["guide"]
    assert case.memory.add_message.call_args.kwargs["content"] == result["final_answer"]
    assert (
        "".join(
            e.data["token"]
            for e in case.events
            if e.type == EventType.AGENT_CONTENT_DELTA
        )
        == result["final_answer"]
    )
    for task in evidence_tasks():
        assert (
            case.coordinator.get_worker(task["assigned_agent"]).evidence_only is False
        )


@pytest.mark.parametrize(
    ("text", "reason", "context", "review"),
    [
        ("完整分析", "stop", {}, True),
        ("指南与实践", "length", {}, True),
        ("说明：指南与实践", "stop", {}, True),
        ("指南与实践", "stop", {"evidence_plan": True}, True),
        ("指南与实践", "stop", {}, False),
    ],
)
async def test_unconfirmed_or_disabled_plan_still_decomposes(
    web, text, reason, context, review
):
    case = web(review=review)
    case.client.chat_with_tools_stream.side_effect = [response(text, reason)]
    with pytest.raises(RoutedNormally):
        await case.run(context=context)
    case.registry.get("clinical_guideline").func.assert_not_awaited()
    case.registry.get("search_knowledge").func.assert_not_awaited()


async def test_questionnaire_still_interrupts_before_workers(web):
    case = web()
    xml = '<questions><question header="持续时间" type="input" required="true"><text>持续多久？</text></question></questions>'
    case.client.chat_with_tools_stream.side_effect = [
        LLMResponse(
            "",
            [ToolCall("q", "question_for_user", {"questionnaire": xml})],
            "tool_calls",
        )
    ]
    assert (await case.run())["_interrupted"]
    case.coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
    case.registry.get("clinical_guideline").func.assert_not_awaited()
    case.verifier.assert_not_awaited()


@pytest.mark.parametrize(
    "change",
    [
        {"agent_id": "diagnostic_agent"},
        {"subtask_type": "invalid"},
        {"subtask_id": "another"},
        {"recent_history": [{"content": "上轮问题"}]},
        {"collected_info": "已有问卷答案"},
    ],
)
def test_lookup_cannot_be_repurposed(web, change):
    case = web()
    worker = case.coordinator.get_worker("research_agent")
    state = {
        "agent_id": worker.agent_id,
        "subtask_id": "clinical_guideline",
        "subtask_type": "public_evidence",
    }
    with pytest.raises(ValueError):
        prepare_lookup(worker, case.registry, {**state, **change})


@pytest.mark.parametrize("restriction", ["role", "skill", "missing"])
async def test_lookup_obeys_existing_permissions(web, restriction):
    case = web()
    worker = case.coordinator.get_worker("research_agent")
    worker.evidence_only = True
    tool = case.registry.get("clinical_guideline")
    if restriction == "role":
        tool.allowed_agents = ["consultation_agent"]
    elif restriction == "skill":
        worker.allowed_skills = frozenset()
    else:
        worker.default_skill = None
    with pytest.raises(ValueError):
        build_agent_subgraph(worker, case.registry, max_tool_calls=2)

    graph = build_agent_subgraph(worker, case.registry, max_tool_calls=1)
    result = await graph.ainvoke(
        {
            "agent_id": worker.agent_id,
            "subtask_id": "clinical_guideline",
            "subtask_type": "public_evidence",
            "question": QUESTION,
        }
    )
    assert result["error"] == "unavailable" and not result.get("references")
    tool.func.assert_not_awaited()


def test_empty_and_unbounded_sources_are_never_used():
    refs = [{"content": s} for s in (None, " ", "甲" * 35000, SOURCE)]
    result = collect_excerpts({"question": QUESTION, "references": refs})
    assert [r["content"] for r in result["references"]] == [SOURCE]


@pytest.mark.parametrize(
    ("style", "marker", "fast"),
    [("auto", "默认短答", True), ("concise", "简洁回答", True), ("detailed", "详细解释", False)],
)
async def test_web_style_reaches_summary_and_review_without_extra_calls(web, style, marker, fast):
    case = web(style=style)
    await case.run()
    planner, synth = case.client.chat_with_tools_stream.call_args_list
    case.verifier.assert_awaited_once()
    assert "reasoning_effort" not in planner.kwargs
    assert case.client.reasoning_effort == "low"
    assert synth.kwargs.get("reasoning_effort") == ("none" if fast else None)
    for call in (synth, case.verifier.call_args):
        system = call.kwargs["messages"][0]
        assert system["role"] == "system"
        assert marker in system["content"] and "禁忌" in system["content"]
        assert "明确要求展开" in system["content"]
    assert "逐句引文" in case.verifier.call_args.kwargs["messages"][0]["content"]


@pytest.mark.parametrize(
    ("style", "marker", "compact"),
    [("auto", "默认短答", True), ("concise", "简洁回答", True), ("detailed", "详细解释", False)],
)
async def test_short_education_keeps_original_lookup_and_one_generation(web, style, marker, compact):
    case = web(style=style)
    question = "用一句话告诉我怎样改善睡眠质量" if compact else "怎样改善睡眠质量"
    case.client.chat_with_tools_stream.side_effect = [response("作息建议。")]
    await case.run(question=question)
    lookup = case.registry.get("search_knowledge").func
    lookup.assert_awaited_once()
    assert lookup.call_args.kwargs["query"] == question
    case.client.chat_with_tools_stream.assert_awaited_once()
    case.verifier.assert_not_awaited()
    messages = case.client.chat_with_tools_stream.call_args.kwargs["messages"]
    assert marker in messages[0]["content"]
    assert ("不再列第二点" in messages[-1]["content"]) == compact
    assert "危险信号" in messages[-1]["content"]


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh"])
async def test_only_low_uses_fast_rewrite_without_changing_the_user_setting(
    web, effort
):
    case = web()
    case.client.reasoning_effort = effort
    await case.run()
    planner, synth = case.client.chat_with_tools_stream.call_args_list
    assert "reasoning_effort" not in planner.kwargs
    assert synth.kwargs.get("reasoning_effort") == ("none" if effort == "low" else None)
    assert case.client.reasoning_effort == effort


@pytest.mark.parametrize(
    "question",
    [
        "我运动后头晕，指南怎么建议？",
        "孩子运动时怎么按照指南补水？",
        "吃药期间如何参考指南安排运动？",
        "高血压合并糖尿病如何按指南安排饮食？",
        "指南推荐怎么安排透析期间的饮食？",
        "比较几份相互冲突的指南，日常饮食怎么做？",
    ],
)
async def test_marker_does_not_override_medical_risk(web, question):
    case = web()
    with pytest.raises(RoutedNormally):
        await case.run(question)
    case.registry.get("clinical_guideline").func.assert_not_awaited()


@pytest.mark.parametrize("reason", ["invalidated", "tool_error", "empty"])
async def test_no_cross_revision_or_failed_sources(web, reason):
    from mediZJ.core.education_search import invalidate_index

    case = web()
    if reason == "invalidated":
        invalidate_index()
    else:
        for name in ("clinical_guideline", "search_knowledge"):
            tool = case.registry.get(name)
            if reason == "tool_error":
                tool.func.return_value["success"] = False
            else:
                tool.func.return_value["references"] = []
    result = await case.run()
    assert "没有找到" in result["final_answer"]
    assert not result["citations"] and SOURCE not in result["final_answer"]
    case.client.chat_with_tools_stream.assert_awaited_once()
    case.verifier.assert_not_awaited()


async def test_partial_lookup_disables_quick_rewrite(web):
    case = web()
    case.registry.get("search_knowledge").func.side_effect = RuntimeError(
        "private info"
    )
    case.verifier.return_value = response(
        '{"decision":"revise","answer":"部分资料未找到。"}'
    )
    result = await case.run()
    assert "private info" not in result["final_answer"]
    assert "reasoning_effort" not in case.client.chat_with_tools_stream.call_args.kwargs
    case.verifier.assert_awaited_once()


async def test_timed_out_synthesis_discards_draft_and_checks_whole_lines(
    web, monkeypatch
):
    from mediZJ.lgraph import supervisor_graph

    monkeypatch.setattr(supervisor_graph, "_EVIDENCE_SYNTHESIS_TIMEOUT", 0.05)
    case = web()
    cancelled = asyncio.Event()

    async def pending(**kwargs):
        if kwargs["tools"]:
            return response("指南与实践")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    case.client.chat_with_tools_stream.side_effect = pending
    case.verifier.return_value = response('{"use":[1]}')
    result = await case.run()
    assert cancelled.is_set() and result["timeout_occurred"]
    assert "资料摘录" in result["final_answer"] and SOURCE in result["final_answer"]
    assert len(result["citations"]) == 1
    assert not result["suggestions"]
    assert case.coordinator.lead_agent.on_thinking is None
    assert case.coordinator.lead_agent.on_thinking_done is None
    assert case.memory.add_message.call_args.kwargs["content"] == result["final_answer"]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("sensitive details"),
        response("sensitive details", "length"),
        LLMResponse("sensitive details", [], "stop", malformed_tool_text=True),
    ],
)
async def test_incomplete_generation_or_error_is_never_published(web, error):
    case = web()
    case.client.chat_with_tools_stream.side_effect = [response("指南与实践"), error]
    case.verifier.return_value = response('{"use":[999]}')
    result = await case.run()
    assert not result["citations"]
    assert "未能完成" in result["final_answer"]
    assert "sensitive details" not in repr(case.events)
    assert "sensitive details" not in str(case.memory.add_message.call_args_list)


async def test_cancellation_is_not_a_timeout_or_an_excuse_to_publish(web):
    case = web()
    summarizing = asyncio.Event()

    async def await_cancellation(**kwargs):
        if kwargs["tools"]:
            return response("指南与实践")
        summarizing.set()
        await asyncio.Event().wait()

    case.client.chat_with_tools_stream.side_effect = await_cancellation
    task = asyncio.create_task(case.run())
    await asyncio.wait_for(summarizing.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    case.verifier.assert_not_awaited()
    case.memory.add_message.assert_not_awaited()


async def test_lookup_timeout_still_requires_full_review(web, monkeypatch):
    from mediZJ.lgraph import supervisor_graph

    monkeypatch.setattr(supervisor_graph, "_LOOKUP_TIMEOUT", 0.06)
    case = web()

    async def wait_forever(**kwargs):
        await asyncio.Event().wait()

    case.registry.get("clinical_guideline").func.side_effect = wait_forever
    case.verifier.return_value = response(
        '{"decision":"revise","answer":"本轮未能核对指南。"}'
    )
    result = await case.run()
    assert result["timeout_occurred"]
    assert result["swarm_subtasks_status"]["clinical_guideline"] == "timeout"
    assert "reasoning_effort" not in case.client.chat_with_tools_stream.call_args.kwargs
    assert (
        "未完成"
        in case.client.chat_with_tools_stream.call_args.kwargs["messages"][-1][
            "content"
        ]
    )
    assert "本轮未能核对指南" in result["final_answer"]
    assert "points" not in case.verifier.call_args.kwargs["messages"][0]["content"]


@pytest.mark.parametrize(
    "verdict",
    [
        {"use": [True]},
        {"use": "1"},
        {"use": [0]},
        {"use": [-1]},
        {"use": [2]},
        {"use": [1, 1]},
        {"use": [1], "answer": "不能展示模型另写的草稿"},
        {"use": []},
    ],
)
async def test_review_may_only_pick_complete_excerpts(web, verdict):
    from mediZJ.swarm.answer_review import review_excerpts

    case = web()
    case.verifier.return_value = response(json.dumps(verdict))
    checked, followups = await review_excerpts(
        case.client,
        {"intent": "medical", "question": QUESTION},
        [{"content": SOURCE, "index": 1}],
        {},
    )
    assert "未能完成" in checked and SOURCE not in checked and not followups


async def test_recovery_cannot_display_personal_or_unsafe_excerpts(web):
    from mediZJ.swarm.answer_review import review_excerpts

    case = web()
    state = {"intent": "medical", "question": QUESTION}
    source = "\n".join(
        [
            "具体内容请查看上述条件后再决定。",
            "建议用药后立即参加活动。",
            "每日三次，每次服用药物。",
            "类型：慢跑、骑车、游泳",
            "<script>插入内容</script>",
            "配料表记录不少于50克",
            "未说明前提的后续限制：",
        ]
    )
    refs = [{"content": source, "index": 1}]
    for change in (
        {"recent_history": [{"content": "隐私"}]},
        {"timeout_occurred": True},
        {},
    ):
        text, followups = await review_excerpts(
            case.client, {**state, **change}, refs, {}
        )
        assert "未能完成" in text and not followups
    case.verifier.assert_not_awaited()


async def test_unverified_revision_can_only_fall_back_to_checked_excerpts(web):
    case = web()
    case.verifier.side_effect = [
        response('{"decision":"revise","answer":"指南建议选菜时记录食材名称[1]。"}'),
        response('{"use":[1]}'),
    ]
    result = await case.run()
    assert case.verifier.await_count == 2
    assert "资料摘录" in result["final_answer"] and SOURCE in result["final_answer"]
    assert "指南建议" not in result["final_answer"]
    assert len(result["citations"]) == 1
    case.memory.clear_session.assert_not_called()


async def test_no_second_review_when_gateway_fails(web):
    case = web()
    case.verifier.side_effect = TimeoutError()
    result = await case.run()
    case.verifier.assert_awaited_once()
    assert "未能完成" in result["final_answer"]
    assert not result["citations"] and not result["suggestions"]
