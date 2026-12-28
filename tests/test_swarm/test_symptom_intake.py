"""用真实图、中断恢复和本地工具权限检查首轮问诊的调用预算。"""

import asyncio
import json
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langgraph.types import Command

from mediZJ.core.llm_client import LLMResponse
from mediZJ.lgraph.evidence_tasks import collect_excerpts
from mediZJ.lgraph.symptom_intake import confirmed_symptoms, grounded_draft, intake_topic, questionnaire
from mediZJ.swarm import swarm_coordinator as sc
from mediZJ.swarm.events import EventType
from mediZJ.swarm.turn_policy import URGENT_CHOICE, WARNING, urgent_answers, urgent_input

QUESTION = "我头好疼啊"
ANSWERS = {"q0": "以上都没有", "q1": "今天开始", "q2": "较轻，基本不影响活动", "q3": "仅此症状，无其他情况"}
DRAFT = "症状加重请及时就医[1]。"
SOURCE = "头痛、腹痛、咽痛等症状加重请及时就医。"


def response(text: str) -> LLMResponse:
    return LLMResponse(text, [], "stop")


@pytest.fixture
def web(monkeypatch):
    memory = SimpleNamespace(
        storage_type="memory", get_recent_messages=AsyncMock(return_value=[]), add_message=AsyncMock(),
    )
    profile = Mock(return_value="暂无")
    similar = AsyncMock(return_value=[])
    monkeypatch.setattr(sc, "PersonalProfile", lambda **kw: SimpleNamespace(to_text=profile))
    monkeypatch.setattr(sc, "ShortTermMemory", lambda **kw: memory)
    monkeypatch.setattr(sc, "LongTermMemory", lambda **kw: SimpleNamespace(
        enabled=True, search_similar_sessions=similar,
    ))
    monkeypatch.setattr(sc, "SessionSummaryManager", Mock)

    def make(adaptive=False, effort="low", review=True, hitl=True, style="auto"):
        verify = AsyncMock(return_value=response('{"decision":"keep"}'))
        client = SimpleNamespace(
            reasoning_effort=effort,
            with_reasoning_effort=Mock(return_value=SimpleNamespace(chat_with_tools=verify)),
            chat=AsyncMock(side_effect=AssertionError("unexpected chat")),
            chat_with_tools=AsyncMock(side_effect=AssertionError("unexpected tool choice")),
            chat_with_tools_stream=AsyncMock(return_value=response(DRAFT)),
        )
        coordinator = sc.SwarmCoordinator(
            llm_client=client, questionnaire_manager=Mock(), review_answers=review, adaptive_rag=adaptive,
            answer_style=style,
        )
        coordinator.lead_agent.assess_and_decompose = AsyncMock(side_effect=NormalPlanning)
        registry = coordinator._tool_registry
        risk = AsyncMock(return_value={"risk_level": "low", "answer": "不能直出的工具草稿"})
        search = AsyncMock(return_value={"references": [
            {"doc_id": "a", "index": 1, "content": SOURCE},
        ]})
        assess_risk = registry.get("assess_risk").func
        registry.get("assess_risk").func = risk
        registry.get("search_knowledge").func = search
        events = []
        graph = coordinator.build_graph(event_callback=events.append, hitl_enabled=hitl)
        config = {"configurable": {"thread_id": "test"}}

        async def ask(question=QUESTION, context=None):
            state = coordinator.build_initial_state(question, context, "test", datetime.now())
            return await graph.ainvoke(state, config)

        async def resume(answers):
            return await graph.ainvoke(Command(resume=answers), config)

        return SimpleNamespace(
            coordinator=coordinator, risk=risk, search=search, ask=ask, resume=resume, events=events,
            memory=memory, similar=similar, client=client, profile=profile, verify=verify,
            draft=client.chat_with_tools_stream, registry=registry, assess_risk=assess_risk,
        )

    return make


class NormalPlanning(Exception):
    """到达常规医疗任务分解即停，不能调用真实外部服务。"""


@pytest.fixture
def article():
    path = Path(__file__).resolve().parents[2] / "mediZJ/knowledge/data/documents/05_symptoms_emergency.txt"
    return {
        "doc_id": "lifestyle_05_symptoms_emergency", "index": 2, "type": "lifestyle",
        "content": path.read_text(encoding="utf-8"),
    }


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize(("question", "answers", "keyword"), [
    ("我头好疼啊", ANSWERS, "休息"),
    ("头痛", {**ANSWERS, "q3": "另有恶心，没有呕吐"}, "恶心"),
    ("肚子疼", {**ANSWERS, "q1": "已持续几天"}, "腹痛已持续"),
])
async def test_one_review_only_when_original_passage_supports_advice(web, article, adaptive, question, answers, keyword):
    case = web(adaptive=adaptive)
    case.search.return_value = {"references": [article]}
    await case.ask(question)
    result = await case.resume(answers)
    case.draft.assert_not_awaited()
    case.client.chat.assert_not_awaited()
    case.client.chat_with_tools.assert_not_awaited()
    case.coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
    case.verify.assert_awaited_once()
    payload = json.loads(case.verify.call_args.kwargs["messages"][-1]["content"])
    assert payload["confirmed"] == result["collected_info"]
    assert keyword in payload["draft"] and "急诊" in payload["draft"]
    assert "低危" not in payload["draft"] and "[1]" in payload["draft"]
    assert ("恶心" in payload["draft"]) == ("恶心" in answers["q3"])
    assert result["final_answer"].startswith(payload["draft"])
    assert result["citations"][0]["doc_id"] == article["doc_id"]


@pytest.mark.parametrize("change", ["timeout", "reject", "detailed", "high", "missing_condition", "wrong_source"])
async def test_local_draft_still_needs_original_conditions_and_independent_review(web, article, change):
    case = web(effort="high" if change == "high" else "low", style="detailed" if change == "detailed" else "auto")
    if change == "missing_condition":
        article["content"] = article["content"].replace("轻中度头痛：", "其他情况：")
    if change == "wrong_source":
        article["doc_id"] = "unrelated"
    if change == "timeout":
        case.verify.side_effect = TimeoutError
    if change == "reject":
        case.verify.return_value = response('{"decision":"clarify","answer":"还需要确认其他情况。"}')
    case.search.return_value = {"references": [article]}
    await case.ask()
    result = await case.resume(ANSWERS)
    case.verify.assert_awaited_once()
    if change in ("timeout", "reject"):
        case.draft.assert_not_awaited()
        expected = "未能完成" if change == "timeout" else "还需要确认"
        assert expected in result["final_answer"]
        assert "休息" not in result["final_answer"] and not result["citations"]
    else:
        case.draft.assert_awaited_once()
        assert "reasoning_effort" not in case.draft.call_args.kwargs


def test_grounded_draft_respects_evidence_index_and_excludes_competing_sources(article):
    state = {"intake_topic": "头痛", "clarify_round": 1, "clarify_rounds": [{"answers": ANSWERS}]}
    assert "[2]" in grounded_draft(state, [article])
    assert not grounded_draft(state, [article, {"doc_id": "other", "content": "其他建议"}])
    assert not grounded_draft({**state, "clarify_round": 2}, [article])
    assert not grounded_draft({**state, "intake_topic": "咽痛"}, [article])
    state["clarify_rounds"] = [{"answers": {**ANSWERS, "q2": "中等，影响活动"}}]
    assert not grounded_draft({**state, "intake_topic": "腹痛"}, [article])


@pytest.mark.parametrize("unsupported", ["目前看属低危。", "你还有恶心。", "轻微头痛伴恶心。"])
async def test_reviewer_cannot_introduce_unconfirmed_symptoms_or_false_reassurance(web, article, unsupported):
    case = web()
    case.search.return_value = {"references": [article]}
    case.verify.return_value = response(json.dumps({"decision": "revise", "answer": unsupported}))
    await case.ask()
    result = await case.resume(ANSWERS)
    assert unsupported not in result["final_answer"] and not result["citations"]
    assert "未能完成" in result["final_answer"]
    case.verify.assert_awaited_once()
    assert "确认的症状是「头痛」" in case.verify.call_args.kwargs["messages"][0]["content"]
    case.draft.assert_not_awaited()


async def test_conditional_warning_is_not_a_claim_about_the_user(web, article):
    case = web()
    case.search.return_value = {"references": [article]}
    warning = "如果头痛伴有恶心且持续不缓解，请及时就医。"
    case.verify.return_value = response(json.dumps({"decision": "revise", "answer": warning}))
    await case.ask()
    result = await case.resume(ANSWERS)
    assert result["final_answer"] == warning


@pytest.mark.parametrize("content", ["broken", "{}", '{"risk_level":"high"}', '{"success":false,"risk_level":"low"}'])
def test_failed_or_unsafe_tool_results_block_local_advice(content):
    result = collect_excerpts({"subtask_id": "assess_risk", "messages": [{"content": content}]})
    assert result["error"] and not result.get("final_answer")


async def test_real_risk_tool_runs_blocking_lookup_off_event_loop(web, monkeypatch, article):
    case = web()
    threads = []

    def lookup(**kwargs):
        threads.append(threading.get_ident())
        return []

    monkeypatch.setitem(case.assess_risk.__globals__, "get_knowledge_base", lambda: SimpleNamespace(search=lookup))
    case.registry.get("assess_risk").func = case.assess_risk
    case.search.return_value = {"references": [article]}
    await case.ask()
    result = await case.resume(ANSWERS)
    assert len(threads) == 1 and threads[0] != threading.get_ident()
    assert result["citations"]
    case.draft.assert_not_awaited()
    case.verify.assert_awaited_once()


@pytest.mark.parametrize("question", [
    "我突然剧烈头痛", "雷击样头疼", "我肚子突然痛得厉害", "咽不下口水", "头疼，突然说不清话",
])
def test_emergency_signal_does_not_wait_for_form(question):
    assert urgent_input(question)
    assert not urgent_input("没有" + question.removeprefix("我").removeprefix("头疼，"))
    assert not urgent_input("什么是雷击样头痛？")


@pytest.mark.parametrize(("question", "term", "effort", "adaptive"), [
    ("头好痛啊", "头痛", "low", True),
    ("我头疼，怎么办？", "头痛", "high", False),
    ("肚子有点痛", "腹痛", "low", False),
    ("请问，我喉咙很疼", "咽痛", "low", True),
])
async def test_zero_calls_until_form_then_only_draft_and_review(web, question, term, effort, adaptive):
    case = web(adaptive, effort)
    first = await case.ask(question)
    form = first["__interrupt__"][0].value
    assert form["questionnaire_data"] == questionnaire(term)
    assert len([e for e in case.events if e.type == EventType.AGENT_QUESTIONNAIRE]) == 1
    case.similar.assert_not_awaited()
    for method in (case.draft, case.verify, case.risk, case.search):
        method.assert_not_awaited()
    completed = await case.resume(ANSWERS)
    assert completed["final_answer"].startswith(DRAFT)
    assert [r["doc_id"] for r in completed["citations"]] == ["a"]
    case.coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
    case.client.chat.assert_not_awaited()
    case.client.chat_with_tools.assert_not_awaited()
    case.risk.assert_awaited_once_with(symptoms=f"{term},今天开始,较轻，基本不影响活动")
    assert case.search.await_args_list[0].kwargs == {"query": term, "max_results": 3}
    assert 1 <= case.search.await_count <= (2 if adaptive else 1)
    case.draft.assert_awaited_once()
    assert "reasoning_effort" not in case.draft.call_args.kwargs
    assert case.client.reasoning_effort == effort
    case.verify.assert_awaited_once()
    case.client.with_reasoning_effort.assert_called_once_with("none")
    draft_prompt = case.draft.call_args.kwargs["messages"][-1]["content"]
    review = json.loads(case.verify.call_args.kwargs["messages"][-1]["content"])
    for text in (draft_prompt, review["confirmed"]):
        assert "今天开始" in text and "较轻" in text
        assert "恶心" not in text and "不能直出的工具草稿" not in text
    assert review["focus"] == "complex" and review["draft"] == DRAFT
    assert case.memory.add_message.await_count == 2
    assert case.memory.add_message.await_args.kwargs["content"] == completed["final_answer"]


async def test_parallel_local_checks_and_revised_text_only(web):
    case = web()
    case.memory.get_recent_messages.return_value = [
        {"role": "user", "content": "你好"}, {"role": "assistant", "content": "您好"},
    ]
    await case.ask()
    ready = asyncio.Event()

    async def wait_for_both(**kwargs):
        if case.risk.await_count and case.search.await_count:
            ready.set()
        await asyncio.wait_for(ready.wait(), 1)
        return case.risk.return_value if "symptoms" in kwargs else case.search.return_value

    case.risk.side_effect = case.search.side_effect = wait_for_both
    revised = "如有变化请及时就医。"
    case.verify.return_value = response(json.dumps({"decision": "revise", "answer": revised}))
    result = await case.resume({**ANSWERS, "q3": "另有恶心，没有呕吐"})
    assert ready.is_set()
    case.risk.assert_awaited_once_with(symptoms="头痛 伴恶心,今天开始,较轻，基本不影响活动")
    assert result["final_answer"] == revised
    assert result["citations"] == []
    tokens = [e.data["token"] for e in case.events if e.type == EventType.AGENT_CONTENT_DELTA]
    assert tokens == [revised]
    assert case.memory.add_message.await_args.kwargs["content"] == revised


async def test_risk_check_includes_duration_and_prevents_routine_advice(web, article):
    case = web()
    case.search.return_value = {"references": [article]}
    case.risk.return_value = {"risk_level": "medium", "answer": "不可直接展示"}
    await case.ask()
    await case.resume({**ANSWERS, "q1": "已持续几天"})
    case.risk.assert_awaited_once_with(symptoms="头痛,已持续几天,较轻，基本不影响活动")
    case.draft.assert_awaited_once()
    text = case.draft.call_args.kwargs["messages"][-1]["content"]
    assert "尽快就医" in text and "不可直接展示" not in text
    case.verify.assert_awaited_once()


@pytest.mark.parametrize("profile", [False, True])
async def test_confirmed_general_education_skips_only_redundant_tool_selection(web, profile):
    case = web()
    if profile:
        case.profile.return_value = "重要健康背景"
    question = "日常有哪些保护牙齿的小习惯"
    case.draft.side_effect = [response("[[EDUCATION]]"), response("认真刷牙。")]
    case.registry.execute_education = AsyncMock(side_effect=AssertionError("not a public cache key"))
    result = await case.ask(question)
    assert result["final_answer"] == "认真刷牙。"
    assert case.draft.await_count == 2
    assert bool(case.draft.call_args.kwargs["tools"]) is profile
    case.registry.execute_education.assert_not_awaited()
    if profile:
        case.search.assert_not_awaited()
    else:
        case.search.assert_awaited_once_with(query=question)
    case.verify.assert_not_awaited()


@pytest.mark.parametrize("urgent", [False, True])
async def test_web_stream_first_event_and_resume_without_leaking_draft(monkeypatch, web, article, urgent):
    from mediZJ.api.models.chat import AnswerRequest, ChatRequest
    from mediZJ.api.routers.chat import submit_answer
    from mediZJ.api.services import chat_service as chat
    from mediZJ.api.services import session_runtime as runtime

    case = web()
    case.search.return_value = {"references": [article]}
    case.coordinator._save_long_term_memory = AsyncMock()
    monkeypatch.setattr(chat, "SwarmCoordinator", lambda **kw: case.coordinator)
    monkeypatch.setattr(chat, "_TRACE_AVAIL", False)
    monkeypatch.setattr(chat, "_prepare_context", AsyncMock(return_value={}))
    monkeypatch.setattr(chat, "_use_adaptive_rag", AsyncMock(return_value=False))
    monkeypatch.setattr(chat, "_save_session_events", lambda *args: None)
    monkeypatch.setattr(chat, "_persist_session_turn", lambda *args: {})
    stream = chat.chat_stream(
        ChatRequest(question=QUESTION, user_id="fixture"),
        SimpleNamespace(is_disconnected=AsyncMock(return_value=False)),
    )
    public = []
    async def read_public():
        async for line in stream:
            item = json.loads(line)
            public.append(item)
            if item["event"] == "start":
                sid = item["data"]["session_id"]
            if item["event"] == "agent_questionnaire":
                case.draft.assert_not_awaited()
                case.verify.assert_not_awaited()
                form = item["data"]["data"]
                assert form["questionnaire_data"]["questions"][0]["options"][0]["urgent"]
                request = AnswerRequest(
                    session_id=sid, questionnaire_id=form["questionnaire_id"],
                    answers={"q0": URGENT_CHOICE} if urgent else ANSWERS,
                )
                assert (await submit_answer(request, {"user_id": "fixture"})).success
                assert not (await submit_answer(request, {"user_id": "fixture"})).success
            if item["event"] == "immediate_warning":
                assert urgent and item["data"]["message"] == WARNING
                case.draft.assert_not_awaited()
                break
        return sid

    try:
        sid = await asyncio.wait_for(read_public(), timeout=5)
    finally:
        await stream.aclose()
    assert runtime.get_runtime(sid) is None and sid not in runtime._answer_queues
    assert sum(e["event"] == "agent_questionnaire" for e in public) == 1
    assert "不能直出的工具草稿" not in str(public)
    if urgent:
        assert public[-1]["event"] == "immediate_warning"
    else:
        case.draft.assert_not_awaited()
        case.verify.assert_awaited_once()
        assert public[-1]["event"] == "done"
        assert "休息" in public[-1]["data"]["answer"]
        assert public[-1]["data"]["time_to_first_token"] is not None
        assert any(e["event"] == "agent_content_delta" for e in public)


@pytest.mark.parametrize("change", [
    {"q0": "不能确定"}, {"q0": ""}, {"q1": ["今天开始"]}, {"q2": "剧烈或正在加重"},
    {"q3": "孕期"}, {"q3": "正在服用布洛芬"}, {"q3": "有其他情况或不确定"},
    {"q1": "更久或反复发作"}, {"extra": "yes"},
])
async def test_ambiguous_answers_resume_normal_clarification(web, change):
    case = web()
    await case.ask()
    with pytest.raises(NormalPlanning):
        await case.resume({**ANSWERS, **change})
    case.draft.assert_awaited_once()
    assert case.draft.call_args.kwargs["tools"]
    case.risk.assert_not_awaited()


@pytest.mark.parametrize("context", [
    {"has_images": True}, {"safety_flags": ["urgent"]}, {"task_id": "task"},
    {"search_mode": "always"}, {"intake_topic": "头痛"}, {"context_from_report": True},
])
def test_form_cannot_override_context(context):
    assert not intake_topic({"question": QUESTION, "intent": "medical", "recent_history": [], "context": context})


@pytest.mark.parametrize("question", [
    "剧烈头痛", "头痛还想吐", "我头痛该吃什么药", "怀孕后我头疼", "孩子肚子痛", "头痛跟胸痛",
    "头痛突然加重", "怎样预防头痛", "嗓子痛咽不下口水", "头痛时说不出话", "你可以直接回答吗",
])
def test_combined_or_ambiguous_input_cannot_use_form(question):
    assert not intake_topic({"question": question, "intent": "medical", "recent_history": []})


@pytest.mark.parametrize("history", [
    None, [{"role": "user", "content": "你好"}],
    [{"role": "user", "content": "你好", "images": ["a"]}, {"role": "assistant", "content": "您好"}],
    [{"role": "assistant", "content": "您好"}, {"role": "user", "content": "你好"}],
])
def test_unavailable_or_incomplete_history_cannot_establish_a_new_topic(history):
    assert not intake_topic({"question": QUESTION, "intent": "medical", "recent_history": history})


@pytest.mark.parametrize("mode", ["no_review", "no_hitl", "history", "profile", "prior_failure"])
async def test_preserve_nonweb_and_medical_context(web, mode):
    case = web(review=mode != "no_review", hitl=mode != "no_hitl")
    if mode == "history":
        case.memory.get_recent_messages.return_value = [
            {"role": "user", "content": "我刚摔了一跤"}, {"role": "assistant", "content": "哪里不舒服？"},
        ]
    if mode == "profile":
        case.profile.return_value = "病史记录：有重要病史"
    if mode == "prior_failure":
        case.memory.get_recent_messages.side_effect = RuntimeError
    with pytest.raises(NormalPlanning):
        await case.ask()
    assert not any(e.type == EventType.AGENT_QUESTIONNAIRE for e in case.events)


def test_danger_signal_only_when_selected_and_form_must_be_complete():
    assert urgent_answers({"q0": URGENT_CHOICE})
    assert not urgent_answers(ANSWERS)
    state = {"intake_topic": "头痛", "clarify_round": 1}
    for answers in [{}, {"q0": URGENT_CHOICE}, {**ANSWERS, "q0": URGENT_CHOICE}]:
        assert not confirmed_symptoms({**state, "clarify_rounds": [{"answers": answers}]})


@pytest.mark.parametrize("failure", ["roles", "risk", "review", "empty", "knowledge"])
async def test_no_publication_of_failed_or_unreviewed_work(web, failure):
    case = web()
    await case.ask()
    if failure == "roles":
        case.registry.get("assess_risk").allowed_agents = []
    if failure == "risk":
        case.risk.side_effect = ValueError
    if failure == "review":
        case.verify.side_effect = TimeoutError
    if failure == "empty":
        case.draft.return_value = response("unfinished")
        case.draft.return_value.finish_reason = "length"
    if failure == "knowledge":
        case.search.return_value = {"references": []}
        case.draft.return_value = response("缺少可核对的原文，请及时就医。")
    result = await case.resume(ANSWERS)
    assert DRAFT not in result["final_answer"]
    assert not result["citations"]
    if failure in ("roles", "risk"):
        case.draft.assert_not_awaited()
        assert result["final_answer"] == WARNING
    if failure == "roles":
        case.risk.assert_not_awaited()
    if failure == "knowledge":
        case.verify.assert_awaited_once()
        assert "缺少" in result["final_answer"]
    assert case.draft.await_count <= 1 and case.verify.await_count <= 1
    assert not any(DRAFT in str(e.data) for e in case.events if e.type == EventType.AGENT_CONTENT_DELTA)
