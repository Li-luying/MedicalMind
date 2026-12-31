"""并行任务缩短写稿和资料传递时仍须遵循用户档位、权限、上下文和复核。"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.core.llm_client import LLMClient, LLMResponse, ToolCall
from mediZJ.lgraph.agent_subgraph import build_agent_subgraph
from mediZJ.lgraph.tool_executor import _model_tool_result
from mediZJ.lgraph.tool_registry import ToolRegistry, VisibleTool
from mediZJ.lgraph.worker import create_worker
from mediZJ.swarm.answer_review import _FALLBACK, review_answer

QUESTION = "如何在多种生活方式建议中合理安排日常运动？"
TARGET = "运动时记录运动时间和场地安排。"
SOURCE = "完整的前文资料。\n" * 148 + TARGET + "\n不能忽略运动前提条件。\n"
RESULT = {
    "answer": SOURCE,
    "references": [
        {"doc_id": "original", "index": 2, "content": SOURCE, "type": "lifestyle"},
    ],
}


@pytest.mark.parametrize(
    ("agent_id", "expected"),
    [
        ("research_agent", "本地指南"),
        ("diagnostic_agent", "危险信号"),
        ("consultation_agent", "相互作用"),
    ],
)
def test_parallel_worker_keeps_role_and_skill_boundaries(agent_id, expected):
    worker = create_worker(agent_id, Mock())
    original = worker.get_base_system_prompt_stable()
    worker.parallel_analysis = True
    worker.allowed_skills = frozenset({worker.default_skill})
    worker.channel_instructions = "\n附加渠道要求"
    prompt = worker.get_base_system_prompt_stable()
    assert expected in prompt and "就医" in prompt and "一个业务工具" in prompt
    assert "附加渠道要求" in prompt and "deep-research" not in prompt
    assert "followups:" not in prompt and len(prompt) < len(original)
    assert (
        worker.format_user_input(
            {"question": QUESTION, "session_id": "private-session"}
        )
        == QUESTION
    )


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("name", ["clinical_guideline", "search_knowledge"])
async def test_parallel_receives_only_relevant_excerpt_while_preserving_sources(
    name, streaming
):
    tool = ToolCall("call-local", name, {"query": "日常运动"})
    client = SimpleNamespace(reasoning_effort="high")
    run = AsyncMock(
        side_effect=[
            LLMResponse(None, [tool], "tool_calls"),
            LLMResponse(TARGET + "[2]", [], "stop"),
        ]
    )
    client.chat_with_tools_stream = client.chat_with_tools_retry = run
    worker = create_worker(
        "research_agent" if name == "clinical_guideline" else "consultation_agent",
        client,
    )
    worker.parallel_analysis = True
    worker.user_context = "用户确认的资料"
    registry = ToolRegistry()
    lookup = AsyncMock(return_value=RESULT)
    registry.register(
        VisibleTool(
            lookup,
            name,
            "本地工具",
            [],
            [worker.default_skill],
            "权限内的技能说明",
        )
    )
    graph = build_agent_subgraph(
        worker, registry, max_tool_calls=1, on_thinking=Mock() if streaming else None
    )
    result = await graph.ainvoke(
        {
            "agent_id": worker.agent_id,
            "question": QUESTION,
            "collected_info": "最新回答",
            "subtask_description": "核对做法",
            "sub_session_id": "private-session",
            "recent_history": [{"role": "user", "content": "前一轮消息"}],
        }
    )
    assert result["final_answer"] == TARGET + "[2]"
    assert result["references"] == RESULT["references"]
    assert SOURCE == result["references"][0]["content"]
    assert client.reasoning_effort == "high"
    lookup.assert_awaited_once_with(query="日常运动")
    assert run.await_count == 2
    last = run.call_args.kwargs
    assert last["tools"] is None and last["temperature"] == 0.2
    messages = last["messages"]
    assert "只提交" in messages[-1]["content"]
    texts = [m.get("content") or "" for m in messages]
    for item in (
        "前一轮消息",
        "最新回答",
        "用户确认的资料",
        "权限内的技能说明",
        "核对做法",
    ):
        assert any(item in s for s in texts)
    assert not any("private-session" in s for s in texts)
    data = json.loads(next(m["content"] for m in messages if m["role"] == "tool"))
    ref = data["references"][0]
    assert ref["index"] == 2 and ref["type"] == "lifestyle"
    assert TARGET in ref["content"] and "不能忽略运动前提条件" in ref["content"]
    assert len(ref["content"]) < len(SOURCE)


@pytest.mark.parametrize("body", [None, "", "甲" * 40000])
def test_no_excerpt_does_not_turn_a_failure_into_evidence(body):
    raw = {"answer": "不完整", "references": [{"index": 1, "content": body}]}
    assert _model_tool_result(
        "clinical_guideline", raw, QUESTION
    ) == _model_tool_result("clinical_guideline", raw)
    assert _model_tool_result("other", RESULT, QUESTION) == RESULT
    error = {**RESULT, "error": "failed"}
    assert _model_tool_result(
        "search_knowledge", error, QUESTION
    ) == _model_tool_result("search_knowledge", error)
    adaptive = {**RESULT, "evidence_status": "conflict"}
    assert (
        _model_tool_result("search_knowledge", adaptive, QUESTION)["evidence_status"]
        == "conflict"
    )


@pytest.mark.parametrize(
    "output",
    [
        LLMResponse("半句", [], "length"),
        LLMResponse("", [], "stop"),
        LLMResponse("不完整的工具调用", [], "stop", malformed_tool_text=True),
    ],
)
async def test_strict_synthesis_only_accepts_complete_output(output):
    client = object.__new__(LLMClient)
    client.chat_with_tools = AsyncMock(return_value=output)
    with pytest.raises(ValueError):
        await client.chat([], require_complete=True)
    assert "require_complete" not in client.chat_with_tools.call_args.kwargs
    assert await client.chat([]) == output.content


@pytest.mark.parametrize("with_tool", [True, False])
async def test_partial_internal_output_never_contributes_to_summary(with_tool):
    registry = ToolRegistry()
    replies = []
    if with_tool:
        registry.register(
            VisibleTool(
                AsyncMock(return_value=RESULT),
                "search_knowledge",
                "检索",
                [],
                ["search-knowledge"],
                "说明",
            )
        )
        replies.append(
            LLMResponse(
                None,
                [ToolCall("call", "search_knowledge", {"query": QUESTION})],
                "tool_calls",
            )
        )
    replies.append(LLMResponse("不能展示的半句", [], "length"))
    client = SimpleNamespace(chat_with_tools_retry=AsyncMock(side_effect=replies))
    worker = create_worker("consultation_agent", client)
    worker.parallel_analysis = True
    graph = build_agent_subgraph(worker, registry, max_tool_calls=1)
    result = await graph.ainvoke({"agent_id": worker.agent_id, "question": QUESTION})
    assert result["error"] == "incomplete" and not result.get("final_answer")


@pytest.mark.parametrize("reason", ["safety", "medication", "complex"])
@pytest.mark.parametrize("decision", ["keep", "revise", "clarify"])
async def test_failed_synthesis_requires_a_new_checked_answer(reason, decision):
    client = Mock()
    checked = "已核对资料，仍需进一步确认。"
    verdict = {"decision": decision, "answer": checked}
    review = AsyncMock(return_value=LLMResponse(json.dumps(verdict), [], "stop"))
    client.with_reasoning_effort.return_value.chat_with_tools = review
    answer, keep = await review_answer(
        client,
        {"question": QUESTION},
        reason,
        "分支内部笔记",
        [],
        {},
        merge_notes=True,
    )
    assert "分支内部笔记" not in answer and keep is False
    assert "不能直接" in review.call_args.kwargs["messages"][0]["content"]
    if decision == "keep":
        assert answer == _FALLBACK[reason]
    else:
        assert checked in answer
        if reason == "safety":
            assert "急救" in answer


@pytest.mark.parametrize(
    ("question", "extra", "roles"),
    [
        ("刚才突然胸痛怎么办？", {}, 2),
        ("有胸痛，指南建议怎么处理？", {}, 3),
        ("现在应该怎么办？", {"clarify_answers": {"q0": ["没有呕吐", "呼吸困难"]}}, 2),
        ("有两种慢性病，想知道风险。", {"clarify_answers": {"q0": "没有胸痛"}}, 0),
        ("高血压合并糖尿病，运动如何安排？请按指南评估风险。", {}, 3),
        ("合并多病，想了解风险和饮食安排，不需要指南。", {}, 0),
        ("高血压合并糖尿病，饮食怎么安排？", {}, 0),
        ("什么是胸痛？", {}, 0),
        ("突然胸痛怎么办？", {"clarify_complete": False}, 0),
        ("突然胸痛怎么办？", {"task_id": "report"}, 0),
        ("突然胸痛怎么办？", {"context": {"has_images": True}}, 0),
        ("突然胸痛怎么办？", {"intent": "others"}, 0),
    ],
)
def test_required_roles_preserve_risk_review_after_clarification(
    question, extra, roles
):
    from mediZJ.lgraph.decompose_rules import required_parallel_tasks

    plan = required_parallel_tasks(
        {"intent": "medical", "question": question, "clarify_complete": True, **extra}
    )
    if not roles:
        assert plan is None
        return
    expected = {"diagnostic_agent", "consultation_agent"}
    if roles == 3:
        expected.add("research_agent")
    assert {task["assigned_agent"] for task in plan} == expected
    assert len({task["id"] for task in plan}) == len(plan) == roles


@pytest.mark.parametrize(
    "extra",
    [
        {"question": "我合并慢性病，运动安排有什么一般原则？"},
        {"question": "有胸痛时怎么按照一般原则运动？"},
        {"question": "服药时的饮食有什么一般原则？"},
        {"question": "运动每次几分钟？只问一般原则。"},
        {"question": "运动方面有什么建议？"},
        {"question": "孕期活动有哪些一般原则？"},
        {"personal_profile": "已确认信息"},
        {"context": {"has_images": True}},
        {"safety_flags": ["flag"]},
        {"similar_memories": [{"content": "历史"}]},
        {"recent_history": [{"role": "user", "content": "上一轮"}]},
    ],
)
def test_personal_treatment_and_history_never_use_direct_note_review(extra):
    from mediZJ.lgraph.decompose_rules import general_lifestyle_request

    state = {"intent": "medical", "question": "饮食有哪些一般原则？"}
    assert general_lifestyle_request(state)
    assert not general_lifestyle_request({**state, **extra})


@pytest.mark.parametrize(
    "extra",
    [
        {"question": "我有高血压合并糖尿病，有哪些风险？请结合指南说说日常怎么管理"},
        {"question": "高血压合并糖尿病，有哪些风险？请结合指南详细说说日常怎么管理"},
        {"question": "高血压合并糖尿病，有哪些用药风险？请结合指南说说日常怎么管理"},
        {"question": "高血压合并糖尿病，有哪些风险？日常怎么管理"},
        {"question": "高血压合并糖尿病，请结合指南说说日常怎么管理"},
        {"clarify_complete": False},
        {"personal_profile": "已确认信息"},
        {"recent_history": [{"role": "user", "content": "上一轮"}]},
        {"clarify_round": 1},
    ],
)
def test_direct_comorbidity_review_requires_general_question_and_complete_routing(extra):
    from mediZJ.lgraph.decompose_rules import general_lifestyle_request

    state = {
        "intent": "medical",
        "clarify_complete": True,
        "question": "高血压合并糖尿病，有哪些风险？请结合指南说说日常怎么管理",
    }
    assert general_lifestyle_request(state)
    assert not general_lifestyle_request({**state, **extra})
