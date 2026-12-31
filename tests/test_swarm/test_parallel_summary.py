"""真实主图不泄露未审核的分支结果，只有完整笔记可以参与汇总。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.core.llm_client import LLMResponse
from mediZJ.lgraph import supervisor_graph as sg
from mediZJ.lgraph.worker import create_worker
from mediZJ.swarm.events import EventType
from mediZJ.swarm.intent_classifier import IntentResult
from mediZJ.swarm.lead_agent import LeadAgent
from mediZJ.swarm.swarm_coordinator import SwarmCoordinator

QUESTION = "合并多种慢性病，怎么安排运动？需要了解风险和指南依据。"
MANAGEMENT_QUESTION = "高血压合并糖尿病，有哪些风险？请结合指南说说日常怎么管理"
REVIEWED = "核实后的回复。"


@pytest.mark.parametrize(
    "mode",
    [
        "complete",
        "deadline",
        "upstream",
        "partial",
        "all_failed",
        "direct",
        "general_management",
        "management_with_history",
        "management_with_invalid_draft_citation",
        "management_after_urgent_history",
        "conflict",
        "high",
    ],
)
async def test_summary_requires_complete_material_and_checked_body(monkeypatch, mode):
    verifier = AsyncMock(
        return_value=LLMResponse(
            json.dumps({"decision": "revise", "answer": REVIEWED}),
            [],
            "stop",
        )
    )
    client = SimpleNamespace(
        with_reasoning_effort=Mock(
            return_value=SimpleNamespace(chat_with_tools=verifier)
        ),
        reasoning_effort="low",
        chat=AsyncMock(return_value="完整汇总草稿"),
    )
    if mode == "deadline":
        monkeypatch.setattr(sg, "_WEB_SYNTHESIS_TIMEOUT", 0.03)

        async def slow(*args, **kwargs):
            await asyncio.Event().wait()

        client.chat.side_effect = slow
    elif mode == "upstream":
        client.chat.side_effect = RuntimeError("private error")
    elif mode == "management_with_invalid_draft_citation":
        client.chat.return_value = "出处错配的草稿[99]"

    lead = LeadAgent(llm_client=client)
    lead.assess_and_decompose = AsyncMock(
        side_effect=AssertionError("已明确三项必要分工")
    )
    lead.answer_instructions = "用户选择详细解释"
    management = mode in (
        "general_management", "management_with_history", "management_with_invalid_draft_citation",
        "management_after_urgent_history",
    )
    compact_draft = mode in ("management_with_history", "management_with_invalid_draft_citation")
    general = management or mode in ("direct", "conflict", "high")
    if general:
        lead.answer_instructions = ""
    if mode == "conflict":
        monkeypatch.setattr(sg, "plan_followup", lambda *_: ("conflict", ""))
    if mode == "high":
        client.reasoning_effort = "high"
    recent = [] if general else [{"role": "user", "content": "上一轮已确认当事人"}]
    if compact_draft:
        recent = [{"role": "user", "content": "日常饮食怎么搭配"}]
    elif mode == "management_after_urgent_history":
        recent = [{"role": "user", "content": "我刚刚突然胸痛"}]
    memory = SimpleNamespace(
        storage_type="redis",
        add_message=AsyncMock(),
        clear_session=Mock(),
        get_recent_messages=AsyncMock(return_value=recent),
    )
    workers = {
        role: create_worker(role, client)
        for role in ("diagnostic_agent", "consultation_agent", "research_agent")
    }
    events = []
    coordinator = SimpleNamespace(
        review_answers=True,
        llm_client=client,
        lead_agent=lead,
        get_worker=workers.get,
        questionnaire_manager=None,
        intent_classifier=SimpleNamespace(
            classify=AsyncMock(return_value=IntentResult("medical", 1.0, "rule"))
        ),
        short_term_memory=memory,
        long_term_memory=SimpleNamespace(
            search_similar_sessions=AsyncMock(return_value=[])
        ),
        personal_profile=SimpleNamespace(to_text=lambda: "暂无"),
        _refresh_worker_profiles=Mock(),
        format_references_section=SwarmCoordinator.format_references_section,
        extract_suggestions=SwarmCoordinator.extract_suggestions,
    )
    visited = set()

    def build_worker(worker, **kwargs):
        assert worker.parallel_analysis and not worker.evidence_only
        assert worker.config["temperature"] == 0.2
        assert worker.short_term_memory is None and kwargs["on_content_token"] is None
        visited.add(worker.agent_id)

        async def invoke(state):
            if mode == "all_failed" or (
                mode == "partial" and worker.agent_id == "research_agent"
            ):
                return {
                    "error": "incomplete",
                    "final_answer": "未完成的草稿",
                    "references": [{"doc_id": "bad"}],
                }
            return {
                "final_answer": "已完成的笔记" + worker.agent_id,
                "references": [{"index": 1, "doc_id": "s", "content": "仅作测试"}]
                if general
                else [],
                "usage": {"total_tokens": 2},
            }

        return SimpleNamespace(ainvoke=invoke)

    monkeypatch.setattr(sg, "build_agent_subgraph", build_worker)
    graph = sg.build_supervisor_graph(
        coordinator, tool_registry=None, event_callback=events.append
    )
    question = QUESTION + "只问一般原则。" if general else QUESTION
    if management:
        question = MANAGEMENT_QUESTION
    result = await graph.ainvoke({"question": question, "session_id": "test"})
    assert visited == set(workers)
    assert all(
        not w.parallel_analysis and w.config["temperature"] != 0.2
        for w in workers.values()
    )
    assert not result["citations"]
    if mode == "all_failed":
        assert "未能完成" in result["final_answer"]
        client.chat.assert_not_awaited()
        verifier.assert_not_awaited()
    elif mode in ("direct", "general_management"):
        client.chat.assert_not_awaited()
        verifier.assert_awaited_once()
        payload = verifier.call_args.kwargs["messages"]
        assert "分项笔记" in payload[0]["content"]
        assert payload[-1]["content"].count("已完成的笔记") == 3
        assert json.loads(payload[-1]["content"])["sources"][0]["content"] == "仅作测试"
        assert result["final_answer"] == REVIEWED and not result["timeout_occurred"]
    else:
        assert result["final_answer"] == REVIEWED
        client.chat.assert_awaited_once()
        messages = client.chat.call_args.args[0]
        if not general:
            assert "详细解释" in messages[0]["content"]
        if recent:
            assert recent[0]["content"] in messages[-1]["content"]
        assert "未完成的草稿" not in messages[-1]["content"]
        options = client.chat.call_args.kwargs
        assert options["require_complete"]
        if compact_draft:
            assert options["reasoning_effort"] == "none" and options["max_tokens"] == 1024
            assert client.reasoning_effort == "low"
        else:
            assert "reasoning_effort" not in options and "max_tokens" not in options
        assert ("部分分析未完成" in messages[-1]["content"]) == (mode == "partial")
        verifier.assert_awaited_once()
        payload = verifier.call_args.kwargs["messages"]
        assert ("分项笔记" in payload[0]["content"]) == (
            mode in ("deadline", "upstream", "management_with_invalid_draft_citation")
        )
        assert "private error" not in repr(payload)
        if mode == "management_with_invalid_draft_citation":
            assert "出处错配的草稿" not in payload[-1]["content"]
            assert payload[-1]["content"].count("已完成的笔记") == 3
        assert result["timeout_occurred"] is (mode == "deadline")
    assert all(e.data.get("answer_preview", "") == "" for e in events)
    assert (
        "".join(
            e.data["token"] for e in events if e.type == EventType.AGENT_CONTENT_DELTA
        )
        == result["final_answer"]
    )
    assert memory.add_message.call_args.kwargs["content"] == result["final_answer"]
    memory.clear_session.assert_not_called()
