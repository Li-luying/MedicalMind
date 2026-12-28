"""回归真实 SupervisorGraph 的复核顺序，模型、知识库和记忆存储均用本地替身。"""

import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.core.llm_client import LLMResponse
from mediZJ.lgraph import supervisor_graph
from mediZJ.lgraph.tool_registry import ToolRegistry
from mediZJ.lgraph.worker import create_worker
from mediZJ.swarm.events import EventType
from mediZJ.swarm.intent_classifier import IntentResult
from mediZJ.swarm.lead_agent import LeadAgent
from mediZJ.swarm.swarm_coordinator import SwarmCoordinator


_DRAFT = "待核对草稿[1]。"
_FOLLOWUPS = "<!--followups: 草稿追问|第二问|第三问-->"
_REVISED = "核实后建议咨询专业人员[2]。"
_EDUCATION = "规律作息有助于改善睡眠质量[1]。"
_SOURCES = [
    {"index": 1, "doc_id": "a", "content": "待核对草稿，规律作息有助于改善睡眠质量", "filename": "甲.txt"},
    {"index": 2, "doc_id": "b", "content": "核实后建议咨询专业人员", "filename": "乙.txt"},
]


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(("question", "reason", "preference", "profile"), [
    ("服用布洛芬有哪些注意事项", "medication", "", None),
    ("服用对乙酰氨基酚有哪些注意事项？", "medication", "", None),
    ("服用布洛芬有哪些注意事项", "medication", "用户选择详细解释。", None),
    ("服用布洛芬有哪些注意事项", "medication", "", "有个人档案"),
    ("高血压合并糖尿病，饮食和运动应该注意什么？", "complex", "", None),
    ("怎样改善睡眠质量", "", "", None),
    ("怎样改善睡眠质量", "", "用户选择详细解释。", None),
    ("怎样改善睡眠质量", "", "", "既往情况"),
    ("怎样改善睡眠质量", "", "用户选择详细解释。", "既往情况"),
    ("怎样改善睡眠质量", "", "", "已验证诊疗策略：保留适用条件"),
])
async def test_stream_memory_and_sources_use_checked_body(
    monkeypatch, question, reason, preference, profile, adaptive,
):
    swarm = reason == "complex"
    events = []
    history = []
    streamable = {}

    async def remember(session_id, role, content):
        history.append((session_id, role, content))

    verifier = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"decision": "revise", "answer": _REVISED}, ensure_ascii=False),
        finish_reason="stop", tool_calls=[], usage={"total_tokens": 7},
    ))
    client = SimpleNamespace(
        with_reasoning_effort=Mock(return_value=SimpleNamespace(chat_with_tools=verifier)),
        chat=AsyncMock(return_value=_DRAFT + _FOLLOWUPS),
        chat_with_tools_stream=AsyncMock(side_effect=AssertionError("复核前不应流式合成")),
    )
    lead = LeadAgent(llm_client=client)
    tasks = [
        {"id": "a", "description": "饮食", "assigned_agent": "consultation_agent"},
        {"id": "b", "description": "运动", "assigned_agent": "diagnostic_agent"},
    ]
    lead.assess_and_decompose = AsyncMock(return_value={"subtasks": tasks if swarm else tasks[:1]})

    def get_worker(name):
        worker = create_worker(name, client)
        worker.channel_instructions = preference
        worker.user_context = profile
        return worker

    coordinator = SimpleNamespace(
        review_answers=True,
        llm_client=client,
        lead_agent=lead,
        get_worker=get_worker,
        questionnaire_manager=None,
        intent_classifier=SimpleNamespace(classify=AsyncMock(return_value=IntentResult("medical", 1.0, "rule"))),
        short_term_memory=SimpleNamespace(
            storage_type="redis", get_recent_messages=AsyncMock(return_value=[]),
            add_message=remember, clear_session=Mock(),
        ),
        long_term_memory=SimpleNamespace(search_similar_sessions=AsyncMock(return_value=[])),
        personal_profile=SimpleNamespace(to_text=lambda: "暂无"),
        _refresh_worker_profiles=Mock(),
        _save_session_summary=Mock(),
        _save_long_term_memory=AsyncMock(),
        format_references_section=SwarmCoordinator.format_references_section,
        extract_suggestions=SwarmCoordinator.extract_suggestions,
    )

    def build_subgraph(*, on_content_token, **kwargs):
        instructions = kwargs["worker"].channel_instructions
        assert ("evidence_status" in instructions) == adaptive
        prompt = kwargs["worker"].get_base_system_prompt_stable()
        # 有档案时保留完整问诊系统提示，最后一轮仍须遵循网页的短答偏好。
        brief = not (reason or preference)
        assert (kwargs["worker"].education_mode == "brief") == brief
        assert ("每条一句，避免铺垫" in prompt) == (brief and not profile)
        assert preference in prompt and kwargs["worker"].user_context == profile
        medication = reason == "medication" and not (preference or profile)
        assert ("用药科普助手" in prompt) == medication
        if medication:
            assert "具体剂量" in prompt and "立即就医" in prompt
            assert "原文直接依据" in prompt and "## 可用 Skills" not in prompt
        if brief and not profile:
            assert "就医" in prompt
            assert "## 可用 Skills" not in prompt and "<!--followups:" in prompt

        async def invoke(state):
            # 如果上层错误地接通高风险草稿的流式通道，这里会立刻泄漏到正文。
            streamable[state["agent_id"]] = on_content_token is not None
            if swarm:
                index = 0 if state["subtask_id"] == "a" else 1
                refs = [{**_SOURCES[index], "index": 1}]
                body = f"分支草稿{state['subtask_id']}[1]。"
            else:
                refs = _SOURCES
                body = _DRAFT if reason else _EDUCATION
            if on_content_token:
                on_content_token(body)
            return {"final_answer": body + _FOLLOWUPS, "references": refs, "usage": {"total_tokens": 3}}

        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(supervisor_graph, "build_agent_subgraph", build_subgraph)
    registry = ToolRegistry(adaptive=True) if adaptive else None
    graph = supervisor_graph.build_supervisor_graph(coordinator, tool_registry=registry, event_callback=events.append)
    started = datetime.now()
    state = await graph.ainvoke({"question": question, "session_id": "test"})
    result = SwarmCoordinator.compose_result(coordinator, question, state, started, "test")
    await result.pop("_ltm_save_task")

    body = _REVISED if reason else _EDUCATION
    source = _SOURCES[1 if reason else 0]
    expected = body + "\n" + SwarmCoordinator.format_references_section([source])
    assert result["swarm_enabled"] is swarm
    assert result["citations"] == [source]
    assert result["answer"] == expected
    assert result["usage"]["total_tokens"] == 3 * len(streamable) + (7 if reason else 0)
    assert history == [("test", "user", question), ("test", "assistant", expected)]
    assert coordinator._save_long_term_memory.call_args.kwargs["answer"] == expected
    if swarm:
        client.chat.assert_awaited_once()
        prompt = client.chat.call_args.args[0][-1]["content"]
        for i, ref in enumerate(_SOURCES, 1):
            assert (f"[{i}] {ref['content']}" in prompt) == adaptive
        assert "分支草稿a[1]" in prompt and "分支草稿b[2]" in prompt
        coordinator._save_session_summary.assert_not_called()
    else:
        client.chat.assert_not_awaited()
        coordinator._save_session_summary.assert_called_once()
        assert coordinator._save_session_summary.call_args.kwargs["final_answer"] == body

    client.chat_with_tools_stream.assert_not_awaited()
    deltas = [event for event in events if event.type == EventType.AGENT_CONTENT_DELTA]
    assert "".join(e.data["token"] for e in deltas) == expected
    stages = [e for e in events if e.type == EventType.THINKING_PROGRESS and e.data.get("stage") == "verify"]
    if reason:
        assert len(stages) == 1 and events.index(stages[0]) < events.index(deltas[0])
        assert not any(streamable.values())
        assert not result["suggestions"]
        verifier.assert_awaited_once()
        payload = json.loads(verifier.call_args.kwargs["messages"][-1]["content"])
        assert payload["focus"] == reason and payload["draft"] == _DRAFT
        assert {source["index"] for source in payload["sources"]} == {1, 2}
    else:
        assert not stages and streamable == {"consultation_agent": True}
        assert result["suggestions"][0] == "草稿追问"
        verifier.assert_not_awaited()
        client.with_reasoning_effort.assert_not_called()
