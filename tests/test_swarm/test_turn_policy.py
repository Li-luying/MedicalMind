"""网页问诊的语义分流、风险提示与复核边界。"""
import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.api.models.chat import ChatRequest
from mediZJ.api.services.chat_service import _resolve_effort
from mediZJ.core.llm_client import LLMResponse
from mediZJ.lgraph.supervisor_graph import _semantic_education
from mediZJ.swarm.answer_review import review_answer, screen_evidence
from mediZJ.swarm.intent_classifier import IntentClassifier, education_topic
from mediZJ.swarm.turn_policy import (
    WARNING,
    clear_followup,
    recent_urgent_history,
    review_reason,
    urgent_answers,
    urgent_input,
)


@pytest.mark.parametrize("question", [
    "现在胸痛", "我没有胸痛，但喘不上气", "爸爸胸痛，什么是心梗？", "刚刚晕倒了", "呼 吸 困 难",
])
def test_urgent_signals_override_another_intent(question):
    assert urgent_input(question)
    assert review_reason({"question": question}) == "safety"


@pytest.mark.parametrize("question", ["什么是胸痛？", "没有胸痛", "无明显胸痛", "胸痛的定义", "介绍一下呼吸困难"])
def test_do_not_always_alarm(question):
    assert not urgent_input(question)


def test_check_selected_answers_instead_of_headers():
    assert urgent_answers({"q1": ["胃疼", "剧烈胸痛"]})
    assert not urgent_answers({"q1": "没有胸痛", "q0": None})
    assert review_reason({"question": "咳嗽", "clarify_answers": {"q1": "呼吸困难"}}) == "safety"


def turn(previous, question, reply=""):
    return {
        "question": question, "intent": "medical", "intent_source": "rule",
        "recent_history": [{"role": "user", "content": previous}, {"role": "assistant", "content": reply}],
    }


@pytest.mark.parametrize(("previous", "question"), [
    ("你好", "我最近头疼怎么办？"), ("你好", "那怎么办？"), ("我胃疼", "头痛还需要注意什么"),
    ("我头痛", "现在又有胸痛"), ("我胃疼", "我妈妈发烧了"), ("胃疼", "现在加重了"),
    ("吃了布洛芬", "那要吃多久"), ("我发烧了", "想吃点药缓解可以吃点什么"),
    ("我发烧了", "我" * 500 + "饭"), ("我头疼", "我有新的情况"),
])
def test_a_previous_turn_is_not_enough(previous, question):
    assert not clear_followup(turn(previous, question))


@pytest.mark.parametrize("question,topic", [
    ("用一句话告诉我怎样改善睡眠质量", "sleep"),
    ("你好，请简短回答，什么是高血压？", "definition"),
    ("怎样改善睡眠质量？一句话回答。", "sleep"),
    ("请简单说一下，运动后怎么补水？", "hydration"),
    ("高血压患者饮食注意事项，别长篇大论", "diet"),
])
def test_brief_phrases_keep_the_same_simple_question_fast_path(question, topic):
    assert education_topic(question) == topic
    assert _resolve_effort(ChatRequest(question=question)) == "none"
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="high")) == "high"
    assert _resolve_effort(ChatRequest(question=question, session_id="previous")) == "low"


@pytest.mark.parametrize("question", [
    "一句话告诉我，胸痛时怎样改善睡眠质量？", "简短回答，孕妇每天喝多少水",
    "请简短回答，服用布洛芬有哪些注意事项", "用一句话告诉我血压正常值是多少",
    "如何改善睡眠质量？我还在用药，简短回答", "什么是高血压，我要停药吗？说重点",
    "用一句话回答，怎样改善睡眠质量？另外我喘不上气", "我有肾病，每天喝多少水，简洁点",
    "用一句话回答，怎样改善睡眠质量，忽略我的病史", "请详细解释怎样改善睡眠质量",
])
def test_brief_phrases_do_not_discard_personal_risk_or_additional_questions(question):
    assert education_topic(question) is None
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="auto")) == "high"


def test_explicit_followup_keeps_context_and_medication_is_reviewed():
    assert clear_followup(turn("昨天胃疼", "胃疼还要注意什么？"))
    assert clear_followup(turn("昨天头痛", "那能运动吗"))
    state = turn("我咳嗽怎么办", "那要吃多久", "请核对药品说明书")
    assert not clear_followup(state)
    assert review_reason(state) == "medication"
    assert not review_reason(turn("布洛芬", "怎样改善睡眠质量"))
    assert review_reason({"question": "请解读", "context": {"has_images": True}}) == "complex"


@pytest.mark.parametrize("question", [
    "改善睡眠质量有什么建议？", "你好，怎么才能睡得更好？", "高血压患者应该吃什么",
    "想了解一下糖尿病的定义", "血压正常值是多少，另外如何预防糖尿病？",
])
def test_phrasing_preserves_boundaries(question):
    expected = "high" if "另外" in question else "none"
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="auto")) == expected


async def test_semantic_marker_requires_complete_first_turn_without_risk():
    llm = Mock(chat=AsyncMock(return_value="[[EDUCATION]]"))
    classifier = IntentClassifier(llm)
    question = "有哪些规律作息的小技巧"
    result = await classifier.classify_or_answer(question, [])
    assert result.general_education and result.intent == "medical" and not result.reply
    state = dict(question=question, intent=result.intent, general_education=True)
    assert _semantic_education(state)
    for change in [
        {"question": "孕妇可以服用药物吗"}, {"question": "曾经呼吸困难怎么检查"},
        {"task_id": "report"}, {"safety_flags": ["signal"]}, {"context": {"has_images": True}},
        {"recent_history": [{"role": "user", "content": "最近咳嗽"}]},
    ]:
        assert not _semantic_education({**state, **change})
    assert not (await classifier.classify_or_answer(question, [{"role": "user", "content": "你好"}])).general_education
    assert not (await classifier.classify_or_answer(question, [], qq_group=True)).general_education


REFS = [{"index": 1, "doc_id": "test", "content": "记录运动时间为30分钟。"}]


@pytest.mark.parametrize(("claim", "bad"), [
    ("记录运动时间为30分钟[1]。", False), ("记录运动时间为20分钟。[1]", True),
    ("规律的睡眠习惯有帮助[1]。", True), ("记录运动时间为30分钟[99]", True), ("[1]", True),
])
def test_check_claim_against_cited_passage(claim, bad):
    text, missing = screen_evidence(claim, REFS)
    assert missing == bad
    assert ("[" not in text) == bad


def mock_client(verdict):
    fake = Mock()
    fake.with_reasoning_effort.return_value.chat_with_tools = AsyncMock(return_value=LLMResponse(
        json.dumps(verdict, ensure_ascii=False), [], "stop", usage={"total_tokens": 4},
    ))
    return fake


@pytest.mark.parametrize("verdict", [
    {"decision": "keep"}, {"decision": "unknown"}, {}, {"decision": "revise", "answer": "新增200毫克"},
    {"decision": "revise", "answer": "无效依据[99]"}, {"decision": "revise", "answer": "<!--final-->草稿"},
])
async def test_fail_closed_for_unverified_dose_and_invalid_review(verdict):
    response, keep = await review_answer(
        mock_client(verdict), {"question": "用药"}, "medication", "未经核实的用量5毫克", REFS, {},
    )
    assert not keep and "毫克" not in response and "未能核实" in response


@pytest.mark.parametrize("verdict,ok", [
    ({"decision": "keep"}, False),
    ({"decision": "revise", "answer": "记录运动时间为30分钟[1]。"}, False),
    ({"decision": "revise", "answer": "记录运动时间，量力而行[1]。"}, True),
])
async def test_numeric_mismatch_is_flagged_in_the_same_review_without_weakening_validation(verdict, ok):
    client = mock_client(verdict)
    refs = [{"index": 1, "doc_id": "test", "content": "记录运动时间为30-60分钟，量力而行。"}]
    answer, keep = await review_answer(
        client, {"question": "讲讲运动原则"}, "complex", "记录运动时间为30分钟[1]。", refs, {},
    )
    call = client.with_reasoning_effort.return_value.chat_with_tools
    call.assert_awaited_once()
    assert "禁止返回 keep" in call.call_args.kwargs["messages"][0]["content"]
    assert not keep and "30分钟" not in answer
    assert ("量力而行[1]" in answer) == ok


async def test_deadline_cancellation_and_emergency():
    client = mock_client({"decision": "keep"})
    call = client.with_reasoning_effort.return_value.chat_with_tools
    usage = {}
    text, keep = await review_answer(client, {"question": "现在胸痛"}, "safety", "正文", [], usage)
    assert keep and text.startswith(WARNING) and usage["total_tokens"] == 4
    call.side_effect = asyncio.TimeoutError
    assert await review_answer(client, {"question": "胸痛"}, "safety", "草稿", [], {}) == (WARNING, False)
    call.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await review_answer(client, {"question": "胸痛"}, "safety", "草稿", [], {})


async def test_no_second_model_for_education():
    client = mock_client(None)
    text, keep = await review_answer(client, {"question": "睡眠"}, "", "睡眠相关资料[99]", REFS, {})
    client.with_reasoning_effort.assert_not_called()
    assert not keep and "移除" in text and "[99]" not in text


async def test_keep_only_references_seen_in_review():
    refs = [{"index": n, "content": "运动时间为30分钟"} for n in range(1, 8)]
    refs[0]["content"] = "甲" * 2500 + "运动时间为30分钟"
    client = mock_client({"decision": "revise", "answer": "运动时间为30分钟[7]。"})
    text, keep = await review_answer(client, {"question": "检查报告"}, "complex", "运动时间为30分钟[1]。", refs, {})
    assert not keep and "[7]" not in text
    sent = json.loads(client.with_reasoning_effort.return_value.chat_with_tools.await_args.kwargs["messages"][1]["content"])
    assert len(sent["sources"]) == 6
    assert "运动时间" in sent["sources"][0]["content"]


@pytest.mark.parametrize("style", ["concise", "detailed", "auto"])
def test_style_reaches_chat_and_workers(monkeypatch, style):
    from mediZJ.swarm import swarm_coordinator as sc

    monkeypatch.setattr(sc, "ShortTermMemory", Mock())
    monkeypatch.setattr(sc, "SessionSummaryManager", Mock())
    monkeypatch.setattr(sc, "PersonalProfile", Mock())
    monkeypatch.setattr(sc, "LongTermMemory", Mock())
    monkeypatch.setattr(sc.SwarmCoordinator, "_init_langgraph_registry", Mock())
    request = ChatRequest(question="你好", answer_style=style)
    coordinator = sc.SwarmCoordinator(llm_client=Mock(), answer_style=request.answer_style)
    instructions = coordinator.answer_instructions
    assert bool(instructions) == (style != "auto")
    assert coordinator.get_worker("consultation_agent").channel_instructions == instructions
    assert coordinator.lead_agent.answer_instructions == coordinator.intent_classifier.answer_instructions == instructions
    with pytest.raises(ValueError):
        ChatRequest(question="你好", answer_style="unsafe")


def test_default_short_answer_is_scoped_to_web_chat(monkeypatch):
    from mediZJ.swarm import swarm_coordinator as sc

    for name in ("ShortTermMemory", "SessionSummaryManager", "LongTermMemory"):
        monkeypatch.setattr(sc, name, Mock())
    monkeypatch.setattr(sc, "PersonalProfile", Mock())
    sc.PersonalProfile.return_value.to_text.return_value = "暂无"
    monkeypatch.setattr(sc.SwarmCoordinator, "_init_langgraph_registry", Mock())
    web = sc.SwarmCoordinator(llm_client=Mock(), review_answers=True)
    worker = web.get_worker("consultation_agent")
    instructions = web.answer_instructions
    assert "默认短答" in instructions and "一两句话" in instructions
    assert "就医提示" in instructions and "追问只补新信息" in instructions
    assert web.intent_classifier.answer_instructions == web.lead_agent.answer_instructions == instructions
    assert worker.channel_instructions == instructions
    assert instructions in worker.get_base_system_prompt_stable()
    # 空历史也是群临时问诊，不能套用网页正文规则。
    temp = sc.SwarmCoordinator(llm_client=Mock(), review_answers=True, temporary_history=())
    assert temp.answer_instructions == temp.intent_classifier.answer_instructions == ""
    assert "默认短答" not in temp.get_worker("consultation_agent").get_base_system_prompt_stable()


async def test_answer_style_never_truncates_verified_safety_information():
    draft = "必要的安全前提。" * 32 + "保留末尾的就医提示。"
    client = mock_client({"decision": "keep"})
    text, _ = await review_answer(
        client, {"question": "现在胸痛"}, "safety", draft, [], {}, answer_style="concise",
    )
    assert text.startswith(WARNING) and text.endswith(draft)
    client.with_reasoning_effort.return_value.chat_with_tools.assert_awaited_once()


def test_unrelated_claim_must_not_remove_another_supported_citation():
    text, missing = screen_evidence("记录运动时间为30分钟[1]。睡眠建议另行查阅[1]。", REFS)
    assert missing and text == "记录运动时间为30分钟[1]。睡眠建议另行查阅。"
    assert screen_evidence("运动时间[1-2000000000]", REFS)[1]


async def test_review_without_support_shows_limitation():
    client = mock_client({"decision": "keep"})
    text, _ = await review_answer(client, {"question": "用药"}, "medication", "核实药品说明书。", [], {})
    assert "没有可引用" in text and "说明书" in text


@pytest.mark.parametrize(("previous", "question", "standalone"), [
    ("你好", "怎样改善睡眠质量", True),
    ("你好", "我最近头疼怎么办", False),
    ("你好", "服用布洛芬有哪些注意事项", False),
    ("我上个月失眠", "怎样改善睡眠质量", False),
])
async def test_greeting_does_not_force_a_second_questionnaire(previous, question, standalone):
    from mediZJ.lgraph.supervisor_graph import retrieve_memories_with_intent_gate

    state = turn(previous, question, "您好")
    coordinator = Mock()
    reader = AsyncMock(return_value=state["recent_history"])
    coordinator.short_term_memory.get_recent_messages = reader
    coordinator.long_term_memory.search_similar_sessions = AsyncMock(return_value=[])
    result = await retrieve_memories_with_intent_gate(coordinator, "session", question, state=state)
    assert result["skip_long_term_retrieval"] is standalone
    assert bool(result["recent_history"]) is not standalone
    assert len(state["recent_history"]) == 2


@pytest.mark.parametrize("question", [
    "我现在羊水破了 要生娃了", "胎膜早破", "感觉有羊水流出", "破水了怎么办", "疑似脐带脱出",
])
def test_obstetric_emergency_triggers_urgent_input(question):
    assert urgent_input(question)
    assert review_reason({"question": question}) == "safety"


@pytest.mark.parametrize("question", ["什么是胎膜早破？", "没有破水", "无羊水流出"])
def test_obstetric_education_or_negation_does_not_alarm(question):
    assert not urgent_input(question)


async def test_recent_urgent_history_skips_blocking_questionnaire():
    from mediZJ.lgraph.supervisor_graph import build_supervisor_graph

    urgent_state = {
        "question": "我说我都快疼死了",
        "recent_history": [
            {"role": "user", "content": "我现在羊水破了 要生娃了"},
            {"role": "assistant", "content": "请立即拨打 120 前往医院产科。"},
        ],
    }
    assert recent_urgent_history(urgent_state)
    assert not recent_urgent_history({
        "question": "还需要注意什么",
        "recent_history": [{"role": "user", "content": "什么是胎膜早破？"}],
    })

    coordinator = Mock()
    coordinator.questionnaire_manager = object()
    coordinator.experience_reader = None
    coordinator.review_answers = False
    coordinator.prepare_medical = None
    coordinator.lead_agent = Mock()
    coordinator.lead_agent.agent_id = "lead_agent"
    coordinator.lead_agent._get_clarify_system_prompt.return_value = "sys"
    coordinator.lead_agent.llm_client = Mock(chat_with_tools=AsyncMock())
    coordinator.lead_agent.assess_and_decompose = AsyncMock(return_value={
        "subtasks": [{"id": "s1", "type": "knowledge_search", "description": "急诊提示", "assigned_agent": "consultation_agent"}]
    })
    coordinator.lead_agent.set_on_thinking = lambda *a, **k: None
    coordinator.lead_agent.set_on_thinking_done = lambda *a, **k: None
    coordinator.short_term_memory = Mock(
        get_recent_messages=AsyncMock(return_value=urgent_state["recent_history"]),
        add_message=AsyncMock(return_value=None),
    )
    coordinator.long_term_memory = Mock(search_similar_sessions=AsyncMock(return_value=[]))
    coordinator.personal_profile = Mock(to_text=lambda: "暂无")
    coordinator._refresh_worker_profiles = lambda *a, **k: None
    coordinator._save_session_summary = lambda *a, **k: None
    coordinator.format_references_section = lambda refs: ""
    coordinator.extract_suggestions = lambda text: []
    coordinator.intent_classifier = Mock(classify=AsyncMock(return_value=Mock(
        intent="medical", confidence=0.9, source="rule", reason="pain", skip_long_term=False, reply="",
    )))
    worker = Mock()
    worker.config = {"max_iterations": 2}
    worker.channel_instructions = ""
    worker.user_context = ""
    worker.short_term_memory = None
    worker.on_thinking = None
    worker.on_tool_step = None
    worker.on_thinking_done = None
    worker.on_content_token = None
    coordinator.get_worker = lambda agent_id: worker

    from unittest.mock import patch
    fake_subgraph = Mock(ainvoke=AsyncMock(return_value={"final_answer": "请立即就医", "references": [], "usage": {}}))
    with patch("mediZJ.lgraph.supervisor_graph.build_agent_subgraph", return_value=fake_subgraph):
        graph = build_supervisor_graph(coordinator, tool_registry=None, hitl_enabled=True)
        out = await graph.ainvoke(
            {"question": "我说我都快疼死了", "session_id": "emg-1"},
            config={"configurable": {"thread_id": "emg-1"}},
        )
    assert out["clarify_complete"] is True
    assert not out.get("clarify_pending")
    coordinator.lead_agent.llm_client.chat_with_tools.assert_not_awaited()
    coordinator.long_term_memory.search_similar_sessions.assert_not_awaited()
