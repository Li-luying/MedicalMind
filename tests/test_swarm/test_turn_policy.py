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
from mediZJ.swarm.intent_classifier import IntentClassifier
from mediZJ.swarm.turn_policy import WARNING, clear_followup, review_reason, urgent_answers, urgent_input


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
