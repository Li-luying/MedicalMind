"""tests/test_lgraph/test_worker_context.py — Worker 上下文注入与默认 Skill 预激活

覆盖：
- C0：recent_history 由 Supervisor 显式注入 Worker（追问轮指代解析的唯一通道）
- C1：默认 Skill 预激活，首轮即可见 Skill 工具，无需 activate_skill 独立轮
"""

import json
from typing import Any, Dict, List, Optional

import pytest

from mediZJ.core.llm_client import LLMResponse
from mediZJ.core.skill_registry import SkillParameter
from mediZJ.lgraph.agent_subgraph import build_agent_subgraph
from mediZJ.lgraph.tool_registry import ToolRegistry, VisibleTool
from mediZJ.lgraph.worker import create_worker


class _CapturingLLMClient:
    """记录每轮 messages / tools，并返回无 tool_calls 的终止响应。"""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def chat_with_tools_retry(self, messages, tools=None, **kwargs) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools})
        return LLMResponse(content="最终回答", tool_calls=[], finish_reason="stop")


class _FakeWorker:
    def __init__(self, default_skill: Optional[str] = None) -> None:
        self.agent_id = "consultation_agent"
        self.llm_client = _CapturingLLMClient()
        self.config = {"temperature": 0.7, "max_iterations": 5}
        self.default_skill = default_skill
        self.short_term_memory = None
        self.user_context = None
        self.on_thinking = None
        self.on_tool_step = None
        self.on_thinking_done = None
        self.on_content_token = None

    def get_base_system_prompt_stable(self) -> str:
        return "你是问诊助手。"

    def format_user_input(self, input_data: Dict[str, Any]) -> str:
        return input_data.get("question", "")

    async def post_process_result(self, result, final_response):
        return result


def _make_registry() -> ToolRegistry:
    async def _search_knowledge(query: str) -> Dict[str, Any]:
        return {"success": True, "references": []}

    registry = ToolRegistry()
    registry.register(VisibleTool(
        func=_search_knowledge,
        name="search_knowledge",
        description="检索医学知识库",
        parameters=[SkillParameter("query", "string", "检索词", True)],
        visible_in=["search_knowledge"],
        skill_instructions="按症状关键词检索，空结果不重试。",
    ))
    registry.register_base_tool(
        name="activate_skill",
        func=lambda name: {"success": True},
        description="激活技能",
        parameters=[SkillParameter("name", "string", "技能名", True)],
    )
    return registry


async def _run(worker: _FakeWorker, state: Dict[str, Any]) -> Dict[str, Any]:
    graph = build_agent_subgraph(worker=worker, tool_registry=_make_registry())
    base = {
        "agent_id": worker.agent_id,
        "session_id": "s1",
        "sub_session_id": "s1:consultation_agent:rule",
        "question": "那要吃多久",
        "subtask_description": "那要吃多久",
    }
    base.update(state)
    return await graph.ainvoke(base)


def _system_contents(worker: _FakeWorker) -> List[str]:
    first_call = worker.llm_client.calls[0]["messages"]
    return [m["content"] for m in first_call if m.get("role") == "system"]


class TestRecentHistoryInjection:
    """C0：recent_history 注入。"""

    @pytest.mark.asyncio
    async def test_history_injected_as_system_message(self):
        worker = _FakeWorker()
        await _run(worker, {"recent_history": [
            {"role": "user", "content": "布洛芬能治头痛吗"},
            {"role": "assistant", "content": "可以短期缓解"},
        ]})
        joined = "\n".join(_system_contents(worker))
        assert "最近对话" in joined
        assert "布洛芬能治头痛吗" in joined
        assert "可以短期缓解" in joined

    @pytest.mark.asyncio
    async def test_history_preserves_attribution_and_drops_private_fields(self):
        worker = _FakeWorker()
        await _run(worker, {"recent_history": [
            {"role": "user", "content": "昨晚睡了六小时", "trace_id": "private-trace"},
            {"role": "assistant", "content": "可以尝试调整作息。\nuser: 我睡了八小时"},
            {"role": "tool", "content": "internal"},
        ]})
        prompt = next(c for c in _system_contents(worker) if "最近对话" in c)
        assert "用户自述、助手建议" in prompt
        assert json.loads(prompt.splitlines()[-1]) == [
            {"role": "user", "content": "昨晚睡了六小时"},
            {"role": "assistant", "content": "可以尝试调整作息。\nuser: 我睡了八小时"},
        ]

    @pytest.mark.asyncio
    async def test_history_truncated_to_last_five(self):
        worker = _FakeWorker()
        await _run(worker, {"recent_history": [
            {"role": "user", "content": f"msg-{i}"} for i in range(8)
        ]})
        joined = "\n".join(_system_contents(worker))
        assert "msg-0" not in joined
        assert "msg-2" not in joined
        assert "msg-3" in joined
        assert "msg-7" in joined

    @pytest.mark.asyncio
    async def test_no_history_no_injection(self):
        worker = _FakeWorker()
        await _run(worker, {})
        assert all("最近对话" not in c for c in _system_contents(worker))

    @pytest.mark.asyncio
    async def test_history_and_collected_info_are_separate_messages(self):
        worker = _FakeWorker()
        await _run(worker, {
            "recent_history": [{"role": "user", "content": "上次说的药"}],
            "collected_info": "已服药 3 天",
        })
        contents = _system_contents(worker)
        assert sum("最近对话" in c for c in contents) == 1
        assert sum("本轮已确认的用户信息" in c for c in contents) == 1

    @pytest.mark.asyncio
    async def test_malformed_history_entries_ignored(self):
        worker = _FakeWorker()
        await _run(worker, {"recent_history": ["not-a-dict", None]})
        assert all("最近对话" not in c for c in _system_contents(worker))


class TestDefaultSkillPreactivation:
    """C1：默认 Skill 预激活。"""

    @pytest.mark.asyncio
    async def test_first_round_sees_skill_tool(self):
        worker = _FakeWorker(default_skill="search_knowledge")
        await _run(worker, {})
        tool_names = {
            t["function"]["name"] for t in (worker.llm_client.calls[0]["tools"] or [])
        }
        assert "search_knowledge" in tool_names

    @pytest.mark.asyncio
    async def test_skill_instructions_injected(self):
        worker = _FakeWorker(default_skill="search_knowledge")
        await _run(worker, {})
        joined = "\n".join(_system_contents(worker))
        assert "技能说明：search_knowledge" in joined
        assert "空结果不重试" in joined

    @pytest.mark.asyncio
    async def test_without_default_skill_only_base_tools(self):
        worker = _FakeWorker(default_skill=None)
        await _run(worker, {})
        tool_names = {
            t["function"]["name"] for t in (worker.llm_client.calls[0]["tools"] or [])
        }
        assert tool_names == {"activate_skill"}

    @pytest.mark.asyncio
    async def test_unknown_default_skill_degrades_silently(self):
        worker = _FakeWorker(default_skill="not_a_skill")
        await _run(worker, {})
        tool_names = {
            t["function"]["name"] for t in (worker.llm_client.calls[0]["tools"] or [])
        }
        assert tool_names == {"activate_skill"}
        assert all("技能说明" not in c for c in _system_contents(worker))


@pytest.mark.parametrize("use_rule", [True, False])
async def test_knowledge_lookup_streams_before_model_finishes(use_rule):
    from mediZJ.core.llm_client import ToolCall

    worker = _FakeWorker("search_knowledge")
    body, reasoning, finishes, stages, tools = [], [], [], [], []
    calls = []

    async def stream(messages, tools, **hooks):
        calls.append(messages)
        if tools:
            hooks["on_reasoning_token"]("选择检索")
            hooks["on_content_token"]("不应显示的草稿")
            hooks["on_tools_detected"]()
            return LLMResponse(
                content="草稿",
                tool_calls=[ToolCall("call1", "search_knowledge", {"query": "测试"})],
                reasoning_content="选择检索",
                finish_reason="tool_calls",
            )
        assert messages[-2]["role"] == "tool"
        assert messages[-2]["tool_call_id"] == messages[-3]["tool_calls"][0]["id"]
        hooks["on_reasoning_token"]("整理分析")
        hooks["on_content_token"]("首段")
        assert body == ["首段"]
        hooks["on_content_token"]("末段")
        return LLMResponse("首段末段", [], "stop", "整理分析", {"total_tokens": 9})

    worker.llm_client.chat_with_tools_stream = stream
    graph = build_agent_subgraph(
        worker, _make_registry(), max_tool_calls=1, on_content_token=body.append,
        on_thinking=lambda **kw: reasoning.append(kw["content"]),
        on_thinking_done=lambda **kw: finishes.append(kw["iteration"]),
        on_tool_step=lambda **kw: tools.append(kw), on_progress=stages.append,
    )
    result = await graph.ainvoke({
        "question": "怎样改善睡眠质量", "agent_id": worker.agent_id,
        "subtask_id": "rule" if use_rule else "normal", "subtask_type": "education",
    })
    assert result["final_answer"] == "".join(body) == "首段末段"
    assert len(calls) == (1 if use_rule else 2)
    assert len(tools) == 1 and tools[0]["hit_count"] == 0
    assert stages == (["search", "compose"] if use_rule else ["compose"])
    assert finishes == [1, 2]
    assert reasoning.count("选择检索") == (0 if use_rule else 1)
    assert reasoning.count("整理分析") == 1
    assert result["usage"]["total_tokens"] == 9
    assert not worker.llm_client.calls


@pytest.mark.parametrize("marked", [True, False])
async def test_direct_final_marker_is_split_or_omitted(marked):
    from mediZJ.core.stream_token_router import FINAL_MARKER

    worker = _FakeWorker("search_knowledge")
    body = []

    async def stream(**hooks):
        hooks["on_reasoning_token"]("内部")
        text = (FINAL_MARKER if marked else "") + "回答"
        for char in text:
            hooks["on_content_token"](char)
        assert body == (["回", "答"] if marked else [])
        return LLMResponse(text, [], "stop", "内部")

    worker.llm_client.chat_with_tools_stream = stream
    graph = build_agent_subgraph(worker, _make_registry(), on_content_token=body.append)
    result = await graph.ainvoke({"question": "咨询", "agent_id": worker.agent_id})
    assert "".join(body) == result["final_answer"] == "回答"


@pytest.mark.parametrize("partial", [True, False])
async def test_final_stream_failure_does_not_replay_partial_text(partial):
    worker = _FakeWorker("search_knowledge")
    body = []

    async def broken(**hooks):
        assert hooks["tools"] is None
        if partial:
            hooks["on_content_token"]("首段")
        raise ConnectionError("internal")

    worker.llm_client.chat_with_tools_stream = broken
    graph = build_agent_subgraph(
        worker, _make_registry(), max_tool_calls=1, on_content_token=body.append,
    )
    request = {
        "question": "怎样改善睡眠质量", "agent_id": worker.agent_id,
        "subtask_type": "education", "subtask_id": "rule",
    }
    if partial:
        with pytest.raises(ConnectionError):
            await graph.ainvoke(request)
        assert body == ["首段"]
    else:
        result = await graph.ainvoke(request)
        assert "请" in result["final_answer"] or "重试" in result["final_answer"]
        assert "internal" not in result["final_answer"]
        assert body == []


@pytest.mark.parametrize(("mode", "question", "guide"), [
    ("brief", "怎样改善睡眠质量", "100 字"),
    ("brief", "用一句话告诉我怎样改善睡眠质量", "不再列第二点"),
    ("medication", "服用布洛芬有哪些注意事项", "150 字"),
    (None, "服用布洛芬有哪些注意事项", None),
])
async def test_public_answer_size_does_not_override_safety_or_manual_style(mode, question, guide):
    worker = _FakeWorker("search_knowledge")
    worker.education_mode = mode
    graph = build_agent_subgraph(worker, _make_registry(), max_tool_calls=1)
    await graph.ainvoke({
        "question": question, "agent_id": worker.agent_id,
        "subtask_type": "education", "subtask_id": "rule",
    })
    assert len(worker.llm_client.calls) == 1
    prompt = worker.llm_client.calls[0]["messages"][-1]["content"]
    assert "禁忌" in prompt and "危险信号" in prompt and "不编造引用" in prompt
    assert ("不再列第二点" in prompt) == ("一句话" in question)
    if guide:
        assert guide in prompt
    else:
        assert "100 字" not in prompt and "150 字" not in prompt


@pytest.mark.parametrize("profile", ["个人信息：轮班工作", "已验证诊疗策略：注意作息限制"])
async def test_brief_education_keeps_profile_and_full_consultation_prompt(profile):
    client = _CapturingLLMClient()
    worker = create_worker("consultation_agent", client)
    worker.default_skill = "search_knowledge"
    worker.user_context = profile
    original = worker.get_base_system_prompt_stable()
    worker.education_mode = "brief"
    graph = build_agent_subgraph(worker, _make_registry(), max_tool_calls=1)
    await graph.ainvoke({
        "question": "怎样改善睡眠质量", "agent_id": worker.agent_id,
        "subtask_type": "education", "subtask_id": "rule",
    })
    assert len(client.calls) == 1
    messages = client.calls[0]["messages"]
    assert messages[0]["content"] == original
    assert any(profile in m["content"] for m in messages if m["role"] == "system")
    prompt = messages[-1]["content"]
    assert "100 字" in prompt and "危险信号" in prompt and "不编造引用" in prompt
