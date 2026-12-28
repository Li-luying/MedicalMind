"""test_swarm/test_intent_classifier.py — 意图识别模块测试

覆盖：LLM 层分类、异常降级、图节点门控生效。
"""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from mediZJ.swarm.intent_classifier import (
    IntentClassifier,
    IntentResult,
    try_rule_classify,
)
from tests.helpers import make_mock_openai_response


def _set_llm_response(mock_llm_client, payload: dict) -> None:
    """让 mock_llm_client.chat 返回指定 JSON 负载。"""
    mock_llm_client.client.chat.completions.create = AsyncMock(
        return_value=make_mock_openai_response(content=json.dumps(payload, ensure_ascii=False))
    )


class TestRuleFastPath:
    """明确医疗和整句闲聊走规则，混合输入优先医疗。"""

    @pytest.mark.parametrize("question", [
        "我头痛怎么办", "血压有点高", "这个药的剂量是多少", "需要复查吗", "要不要就医",
    ])
    def test_medical_keywords_hit(self, question):
        result = try_rule_classify(question)
        assert result is not None
        assert result.intent == "medical"
        assert result.source == "rule"

    @pytest.mark.parametrize("question", ["你好，感觉不太好", "今天天气不错", "", "   "])
    def test_non_medical_falls_back_to_llm(self, question):
        assert try_rule_classify(question) is None

    @pytest.mark.parametrize("question", [
        "你好", "你好呀！", "您好，在吗？", "谢谢你，拜拜！", "Hello!", "Hi👋",
        "你是谁？", "你能做什么", "晚上好", "辛苦了", "请问，什么是高血压？",
    ])
    async def test_explicit_social_or_education_needs_no_classifier_call(self, mock_llm_client, question):
        create = AsyncMock()
        mock_llm_client.client.chat.completions.create = create
        result = await IntentClassifier(llm_client=mock_llm_client).classify(question)
        create.assert_not_awaited()
        assert result.source == "rule"
        assert result.skip_long_term == ("高血压" not in question)

    @pytest.mark.parametrize("question", [
        "你好，我头痛", "您好，最近没精神", "谢谢！另外想问药怎么吃", "在吗？我有点喘",
        "早上好，怎么判断过敏", "我刚才问了什么", "hello, I feel sick", "谢谢，孩子不舒服",
    ])
    def test_mixed_or_ambiguous_input_never_takes_chat_shortcut(self, question):
        result = try_rule_classify(question)
        assert result is None or not result.skip_long_term

    def test_rule_confidence_below_clarify_threshold(self):
        # 置信度不得填 1.0：它是 clarify 短路门限的输入，
        # 填满会让规则命中隐式跳过澄清判定。
        result = try_rule_classify("我头痛")
        assert result.confidence < 0.95

    @pytest.mark.asyncio
    async def test_classify_skips_llm_on_rule_hit(self, mock_llm_client):
        create_mock = AsyncMock()
        mock_llm_client.client.chat.completions.create = create_mock
        result = await IntentClassifier(llm_client=mock_llm_client).classify("我肚子疼")
        create_mock.assert_not_awaited()
        assert result.source == "rule"
        assert result.skip_long_term is False

    @pytest.mark.asyncio
    async def test_classify_calls_llm_when_rule_misses(self, mock_llm_client):
        _set_llm_response(mock_llm_client, {"intent": "others", "confidence": 0.95})
        result = await IntentClassifier(llm_client=mock_llm_client).classify("今天几号")
        assert result.source == "llm"
        assert result.intent == "others"

    def test_greeting_with_medical_word_judged_medical(self):
        # 含医疗词的寒暄句被判 medical 属可接受偏保守：
        # 代价是多走一次医疗链路，而不是丢掉医疗诉求。
        result = try_rule_classify("你好呀，顺便问下我头痛")
        assert result is not None
        assert result.intent == "medical"


class TestIntentClassifierLLM:
    """LLM 层分类行为。"""

    @pytest.mark.asyncio
    async def test_others_skips_long_term(self, mock_llm_client):
        _set_llm_response(mock_llm_client, {"intent": "others", "confidence": 0.95, "reason": "寒暄"})
        classifier = IntentClassifier(llm_client=mock_llm_client)
        result = await classifier.classify("今天天气不错")
        assert result.intent == "others"
        assert result.source == "llm"
        assert result.skip_long_term is True

    @pytest.mark.asyncio
    async def test_medical_does_not_skip(self, mock_llm_client):
        # 用不含医疗关键词的表述，确保走到 LLM 分支
        _set_llm_response(mock_llm_client, {"intent": "medical", "confidence": 0.98, "reason": "症状咨询"})
        classifier = IntentClassifier(llm_client=mock_llm_client)
        result = await classifier.classify("最近总是没精神")
        assert result.intent == "medical"
        assert result.source == "llm"
        assert result.skip_long_term is False

    @pytest.mark.asyncio
    async def test_composite_greeting_with_medical_does_not_skip(self, mock_llm_client):
        # 寒暄开头 + 医疗诉求 → medical，不跳过
        _set_llm_response(mock_llm_client, {"intent": "medical", "confidence": 0.9, "reason": "寒暄开头但含医疗诉求"})
        classifier = IntentClassifier(llm_client=mock_llm_client)
        result = await classifier.classify("你好，我最近头晕")
        assert result.intent == "medical"
        assert result.skip_long_term is False

    @pytest.mark.asyncio
    async def test_confidence_clamped_to_range(self, mock_llm_client):
        _set_llm_response(mock_llm_client, {"intent": "medical", "confidence": 1.5})
        result = await IntentClassifier(llm_client=mock_llm_client).classify("测试")
        assert result.confidence == 1.0

    @pytest.mark.asyncio
    async def test_prompt_rendered_with_question(self, mock_llm_client):
        create_mock = AsyncMock(return_value=make_mock_openai_response(content=json.dumps({"intent": "medical"})))
        mock_llm_client.client.chat.completions.create = create_mock
        await IntentClassifier(llm_client=mock_llm_client).classify("最近总是没精神")
        call_args = create_mock.call_args
        assert call_args.kwargs["temperature"] == 0
        assert call_args.kwargs["response_format"] == {"type": "json_object"}
        user_prompt = call_args.kwargs["messages"][1]["content"]
        assert "最近总是没精神" in user_prompt


class TestIntentClassifierFallback:
    """异常降级：一律 medical（不跳过），source=fallback。"""

    @pytest.mark.asyncio
    async def test_invalid_json_falls_back_to_medical(self, mock_llm_client):
        mock_llm_client.client.chat.completions.create = AsyncMock(
            return_value=make_mock_openai_response(content="not-a-json")
        )
        result = await IntentClassifier(llm_client=mock_llm_client).classify("今天天气不错")
        assert result.intent == "medical"
        assert result.source == "fallback"
        assert result.skip_long_term is False

    @pytest.mark.asyncio
    async def test_timeout_falls_back_to_medical(self, mock_llm_client):
        async def _slow(*args, **kwargs):
            await asyncio.sleep(10)

        mock_llm_client.client.chat.completions.create = _slow
        classifier = IntentClassifier(llm_client=mock_llm_client, timeout=0.01)
        result = await classifier.classify("今天天气不错")
        assert result.intent == "medical"
        assert result.source == "fallback"

    @pytest.mark.asyncio
    async def test_network_error_falls_back_to_medical(self, mock_llm_client):
        mock_llm_client.client.chat.completions.create = AsyncMock(
            side_effect=RuntimeError("network down")
        )
        result = await IntentClassifier(llm_client=mock_llm_client).classify("今天天气不错")
        assert result.intent == "medical"
        assert result.source == "fallback"

    @pytest.mark.asyncio
    async def test_unknown_intent_normalized_to_medical(self, mock_llm_client):
        _set_llm_response(mock_llm_client, {"intent": "chitchat"})  # 未知值 → 保守 medical
        result = await IntentClassifier(llm_client=mock_llm_client).classify("今天天气不错")
        assert result.intent == "medical"
        assert result.source == "fallback"
        assert result.skip_long_term is False


class TestIntentResult:
    """IntentResult 派生属性。"""

    def test_skip_long_term_only_for_others(self):
        assert IntentResult(intent="others", confidence=0.9, source="llm").skip_long_term is True
        assert IntentResult(intent="medical", confidence=0.9, source="llm").skip_long_term is False


class TestRetrieveMemoriesGate:
    """门控函数级测试：意图门控是否真正生效（mock coordinator）。"""

    def _make_coordinator(self, intent: str):
        coordinator = type("Coordinator", (), {})()
        coordinator.short_term_memory = type("STM", (), {
            "get_recent_messages": AsyncMock(return_value=[{"role": "user", "content": "hi"}]),
        })()
        coordinator.long_term_memory = type("LTM", (), {
            "search_similar_sessions": AsyncMock(return_value=[{"memory_id": "m1"}]),
        })()
        coordinator.personal_profile = type("PP", (), {"to_text": lambda self: "男，30岁"})()
        coordinator.intent_classifier = type("IC", (), {
            "classify": AsyncMock(return_value=IntentResult(
                intent=intent, confidence=0.9, source="llm", reason="test",
            )),
        })()
        return coordinator

    @pytest.mark.asyncio
    async def test_others_skips_mem0(self):
        from mediZJ.lgraph.supervisor_graph import retrieve_memories_with_intent_gate

        coordinator = self._make_coordinator(intent="others")
        result = await retrieve_memories_with_intent_gate(
            coordinator,
            session_id="s1",
            question="你好",
            intent="others",
        )

        coordinator.long_term_memory.search_similar_sessions.assert_not_awaited()
        coordinator.short_term_memory.get_recent_messages.assert_awaited_once()
        assert result["skip_long_term_retrieval"] is True
        assert result["similar_memories"] == []

    @pytest.mark.asyncio
    async def test_medical_calls_mem0(self):
        from mediZJ.lgraph.supervisor_graph import retrieve_memories_with_intent_gate

        coordinator = self._make_coordinator(intent="medical")
        result = await retrieve_memories_with_intent_gate(
            coordinator,
            session_id="s2",
            question="我头痛",
            intent="medical",
        )

        coordinator.long_term_memory.search_similar_sessions.assert_awaited_once()
        assert result["skip_long_term_retrieval"] is False
        assert result["similar_memories"] == [{"memory_id": "m1"}]

    @pytest.mark.asyncio
    async def test_mem0_failure_degrades_to_empty(self):
        from mediZJ.lgraph.supervisor_graph import retrieve_memories_with_intent_gate

        coordinator = self._make_coordinator(intent="medical")
        coordinator.long_term_memory.search_similar_sessions = AsyncMock(
            side_effect=RuntimeError("mem0 down")
        )
        result = await retrieve_memories_with_intent_gate(
            coordinator,
            session_id="s3",
            question="我头痛",
            intent="medical",
        )

        assert result["skip_long_term_retrieval"] is False
        assert result["similar_memories"] == []


class TestChatModeRouting:
    """图级测试：others 意图 → chat_reply 直答，medical → 正常澄清/分解。"""

    def _make_coordinator(self, intent: str, chat_answer: str = "你好！有什么可以帮您？"):
        from unittest.mock import AsyncMock, MagicMock

        coordinator = type("Coordinator", (), {})()
        coordinator.short_term_memory = type("STM", (), {
            "get_recent_messages": AsyncMock(return_value=[]),
            "add_message": AsyncMock(return_value=None),
        })()
        coordinator.long_term_memory = type("LTM", (), {
            "search_similar_sessions": AsyncMock(return_value=[]),
        })()
        coordinator.personal_profile = type("PP", (), {"to_text": lambda self: "暂无"})()
        coordinator.questionnaire_manager = None  # 无问卷管理器，clarify 直接跳过
        coordinator._refresh_worker_profiles = lambda *args, **kwargs: None
        coordinator._save_long_term_memory = AsyncMock(return_value=None)

        # mock Worker（build_supervisor_graph 构造时会访问 get_worker）
        coordinator.get_worker = lambda agent_id: MagicMock()

        # mock LeadAgent：chat_reply 返回固定文本，assess_and_decompose 返回单任务
        coordinator.lead_agent = type("LA", (), {
            "chat_reply": AsyncMock(return_value={"answer": chat_answer}),
            "assess_and_decompose": AsyncMock(return_value={
                "subtasks": [{"description": "回答用户问题",
                              "assigned_agent": "consultation_agent"}],
            }),
            "clarify": AsyncMock(return_value={
                "clarified": False, "collected_info": "", "raw_answers": {},
            }),
            "set_on_thinking": lambda *a, **k: None,
            "set_on_thinking_done": lambda *a, **k: None,
        })()

        # 注入固定意图
        coordinator.intent_classifier = type("IC", (), {
            "classify": AsyncMock(return_value=IntentResult(
                intent=intent, confidence=0.9, source="llm", reason="test",
            )),
        })()
        return coordinator

    @pytest.mark.asyncio
    async def test_others_routes_to_chat_reply(self):
        from mediZJ.lgraph.supervisor_graph import build_supervisor_graph

        coordinator = self._make_coordinator(intent="others")
        graph = build_supervisor_graph(coordinator, tool_registry=None)
        result_state = await graph.ainvoke(
            {"question": "你好", "session_id": "c1"},
            config={"configurable": {"thread_id": "c1"}},
        )

        # 走了 chat_reply，没走任务分解
        coordinator.lead_agent.chat_reply.assert_awaited_once()
        coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
        assert result_state["mode"] == "chat"
        assert result_state["final_answer"] == "你好！有什么可以帮您？"
        assert result_state["chat_mode"] is True
        assert result_state["agents_involved"] == ["lead_agent"]
        # 闲聊模式不保存 LTM
        coordinator._save_long_term_memory.assert_not_awaited()
        # 但会写入短期记忆（user + assistant），保证后续"我刚才问了什么"可召回
        stm_calls = coordinator.short_term_memory.add_message.await_args_list
        assert len(stm_calls) == 2
        assert stm_calls[0].kwargs["role"] == "user"
        assert stm_calls[0].kwargs["content"] == "你好"
        assert stm_calls[1].kwargs["role"] == "assistant"
        assert stm_calls[1].kwargs["content"] == "你好！有什么可以帮您？"

    @pytest.mark.asyncio
    async def test_medical_does_not_route_to_chat(self):
        """medical 意图：路由到正常流程（先检索记忆），不是 chat_reply。"""
        from mediZJ.lgraph.supervisor_graph import route_by_intent

        # others 意图（chat_mode=True）→ chat_reply
        assert route_by_intent({"chat_mode": True, "intent": "others"}) == "chat_reply"
        # others 意图（仅 intent 字段）→ chat_reply
        assert route_by_intent({"intent": "others"}) == "chat_reply"
        # medical 意图 → 先检索记忆（再进入澄清决策）
        assert route_by_intent({"intent": "medical", "chat_mode": False}) == "retrieve_memories"
        # 缺省（无意图信息，如异常降级）→ 保守走正常流程
        assert route_by_intent({}) == "retrieve_memories"


class TestEventType:
    """事件类型注册。"""

    def test_intent_classified_event_type(self):
        from mediZJ.swarm.events import EventType
        assert EventType.INTENT_CLASSIFIED.value == "intent_classified"


class TestGeneralQuestions:
    """同一次调用完成非医疗识别和回答，并保留多轮上下文。"""

    @pytest.mark.parametrize("question", [
        "请检查代码", "用 Python 开发医院管理系统", "如何检查一个包裹是否丢失",
        "写一篇关于医生的小说", "这篇论文的痛点是什么", "帮我比较两条旅行路线",
    ])
    def test_topic_needs_semantic_routing(self, question):
        assert try_rule_classify(question) is None

    @pytest.mark.parametrize("question", [
        "你好，2+3，我头疼怎么办", "写代码的时候我突然胸痛", "讲个笑话，我现在头晕",
    ])
    def test_medical_request_in_other_topic(self, question):
        assert try_rule_classify(question).intent == "medical"

    async def test_joint_stream_uses_recent_turn_and_never_calls_second_model(self):
        from unittest.mock import MagicMock

        from mediZJ.core.llm_client import LLMResponse
        from mediZJ.lgraph.supervisor_graph import build_supervisor_graph
        from mediZJ.swarm.events import EventType

        coordinator = TestChatModeRouting()._make_coordinator("others")
        coordinator.prepare_medical = MagicMock()
        coordinator.get_worker = MagicMock()
        coordinator.experience_reader = MagicMock()
        coordinator.short_term_memory.get_recent_messages.return_value = [
            {"role": "system", "content": "勿引入历史系统消息"},
            {"role": "user", "content": "用 Python 写 hello"},
            {"role": "assistant", "content": "def hello(): pass"},
        ]
        events = []
        client = MagicMock()
        answer = "function hello() {}"

        async def model(**kwargs):
            assert kwargs["tools"] is None
            assert "用户自述、助手建议" in kwargs["messages"][0]["content"]
            history = kwargs["messages"][1:]
            assert [m["role"] for m in history] == ["user", "assistant", "user"]
            assert history[1]["content"] == "def hello(): pass"
            assert history[-1]["content"] == "改成 JS，保留名字"
            for _ in range(2):
                kwargs["on_reasoning_token"]("内部信息")
            for part in ("  <!--fi", "nal-->", "\nfunction "):
                kwargs["on_content_token"](part)
            assert [e.type for e in events] == [
                EventType.THINKING_PROGRESS, EventType.INTENT_CLASSIFIED, EventType.AGENT_CONTENT_DELTA,
            ]
            assert events[0].data == {"stage": "analyze"}
            assert events[1].data["intent"] == "others"
            assert events[2].data == {"is_final": True, "token": "function "}
            kwargs["on_content_token"]("hello() {}")
            return LLMResponse("  <!--final-->\n" + answer, [], "stop")

        client.chat_with_tools_stream = AsyncMock(side_effect=model)
        coordinator.intent_classifier = IntentClassifier(client)
        graph = build_supervisor_graph(coordinator, None, event_callback=events.append)
        state = await graph.ainvoke({"question": "改成 JS，保留名字", "session_id": "general"})
        assert state["chat_mode"] and state["skip_long_term_retrieval"]
        assert state["final_answer"] == answer
        assert "".join(e.data.get("token", "") for e in events) == answer
        assert "内部信息" not in str(events)
        client.chat_with_tools_stream.assert_awaited_once()
        client.chat.assert_not_called()
        coordinator.short_term_memory.get_recent_messages.assert_awaited_once_with(session_id="general", limit=8)
        assert coordinator.short_term_memory.add_message.await_count == 2
        coordinator.lead_agent.chat_reply.assert_not_awaited()
        coordinator.lead_agent.assess_and_decompose.assert_not_awaited()
        coordinator.lead_agent.clarify.assert_not_awaited()
        coordinator.long_term_memory.search_similar_sessions.assert_not_awaited()
        coordinator.prepare_medical.assert_not_called()
        coordinator.experience_reader.assert_not_called()
        coordinator.get_worker.assert_not_called()

    async def test_nonstream_general(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.chat = AsyncMock(return_value=" <!--final-->\n408")
        result = await IntentClassifier(client).classify_or_answer("24×17", [])
        assert result.intent == "others" and result.reply == "408"
        client.chat.assert_awaited_once()
        client.chat_with_tools_stream.assert_not_called()

    @pytest.mark.parametrize(("question", "reply"), [
        ("24 乘以 17 等于多少？只回答数字。", "408"),
        ("1.2 减去 3.7 是多少？", "-2.5"),
        ("3×8", "24"),
    ])
    async def test_bare_number_for_standalone_math(self, question, reply):
        client = AsyncMock()
        client.chat.return_value = "\n" + reply + " "
        result = await IntentClassifier(client).classify_or_answer(question, [])
        assert result.skip_long_term and result.reply == reply
        client.chat.assert_awaited_once()

    async def test_bare_calculation_followup_waits_for_complete_stream(self):
        from mediZJ.core.llm_client import LLMResponse

        chunks = []
        client = AsyncMock()
        history = [
            {"role": "user", "content": "24 乘以 17 等于多少？只回答数字。"},
            {"role": "assistant", "content": "408"},
            {"role": "user", "content": "把上一个结果再加 2，只回答数字。"},
            {"role": "assistant", "content": "410"},
        ]

        async def model(**kwargs):
            for chunk in ("4", "1", "1"):
                kwargs["on_content_token"](chunk)
                assert not chunks
            return LLMResponse("411", [], "stop")

        client.chat_with_tools_stream.side_effect = model
        result = await IntentClassifier(client).classify_or_answer(
            "再加 1", history, chunks.append
        )
        assert result.skip_long_term and result.reply == "411" and chunks == ["411"]
        client.chat_with_tools_stream.assert_awaited_once()
        client.chat.assert_not_called()

    @pytest.mark.parametrize(("question", "prior", "reply", "finish"), [
        ("120/80", [], "120", "stop"),
        ("每天服用 2 片，再加 1 片可以吗", [], "3", "stop"),
        ("2+3，我头痛", [], "5", "stop"),
        ("2+3", [], "5 毫克", "stop"),
        ("2+3", [], "5", "length"),
        ("2+3", [], "5", "content_filter"),
        ("2+3", [], "[[MEDICAL]]", "stop"),
        ("2+3", [], "<think>内部</think>5", "stop"),
        ("再加 2", [], "4", "stop"),
        ("把上一个结果再加 2，只回答数字。", ["这个药每天吃几片？", "1"], "3", "stop"),
        ("再加 1", ["算一下1+2", "3片"], "4", "stop"),
        ("再加 1", ["算一下1+2"], "4", "stop"),
        ("再加 1", ["再乘 2", "4"], "5", "stop"),
        ("2+3", ["血糖正常值是多少", "5"], "5", "stop"),
    ])
    async def test_bare_number_does_not_bypass_medical_route(self, question, prior, reply, finish):
        from mediZJ.core.llm_client import LLMResponse

        client = AsyncMock()
        client.chat_with_tools_stream.return_value = LLMResponse(reply, [], finish)
        history = [
            {"role": role, "content": text}
            for role, text in zip(("user", "assistant"), prior)
        ]
        chunks = []
        result = await IntentClassifier(client).classify_or_answer(question, history, chunks.append)
        assert not result.skip_long_term and not result.reply and not chunks

    @pytest.mark.parametrize(("text", "source"), [
        ("[[MEDICAL]]", "llm"), ("", "fallback"), ("<!--final-->", "fallback"),
        ("内部文字<!--final-->答案", "fallback"), ("未知格式", "fallback"),
    ])
    async def test_uncertain_or_medical_never_streams_a_draft(self, text, source):
        from unittest.mock import MagicMock

        from mediZJ.core.llm_client import LLMResponse

        async def model(**kwargs):
            for char in text:
                kwargs["on_content_token"](char)
            return LLMResponse(text, [], "stop")

        client = MagicMock()
        client.chat_with_tools_stream = AsyncMock(side_effect=model)
        chunks = []
        result = await IntentClassifier(client).classify_or_answer("接着说", [], chunks.append)
        assert not chunks
        assert result.source == source and not result.skip_long_term
        assert not result.reply

    async def test_network_failure_before_or_after_public_text(self):
        from unittest.mock import MagicMock

        from mediZJ.swarm.lead_agent import LeadAgent

        client = MagicMock()
        client.chat = AsyncMock(side_effect=TimeoutError())
        result = await IntentClassifier(client).classify_or_answer("怎么处理", [])
        assert result.intent == "medical" and result.source == "fallback"

        async def broken(**kwargs):
            kwargs["on_content_token"]("<!--final-->已经输出")
            raise ConnectionError("interrupted")

        client.chat_with_tools_stream = AsyncMock(side_effect=broken)
        chunks = []
        with pytest.raises(ConnectionError):
            await IntentClassifier(client).classify_or_answer("写一篇作文", [], chunks.append)
        assert chunks == ["已经输出"]
        with pytest.raises(ConnectionError):
            await LeadAgent(client).chat_reply("你好", event_callback=lambda _: None)

    @pytest.mark.parametrize("question", ["你真的很蠢", "你这回复的也太慢了吧"])
    async def test_unmarked_casual_reply_recovered_via_json_gate(self, question):
        from mediZJ.core.llm_client import LLMResponse

        reply = "抱歉让你久等了，你可以直接告诉我需要什么帮助。"
        client = AsyncMock()
        client.chat_with_tools_stream.return_value = LLMResponse(reply, [], "stop")
        client.chat.return_value = json.dumps(
            {"intent": "others", "confidence": 0.96, "reason": "吐槽回复慢"}, ensure_ascii=False
        )
        chunks = []
        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好，有什么可以帮您？"},
        ]
        result = await IntentClassifier(client).classify_or_answer(question, history, chunks.append)
        assert result.intent == "others"
        assert result.source == "llm"
        assert result.reply == reply
        assert chunks == [reply]
        assert client.chat_with_tools_stream.await_args.kwargs["reasoning_effort"] == "none"
        assert client.chat.await_args.kwargs["reasoning_effort"] == "none"
        assert "你好" in client.chat.await_args.args[0][1]["content"]

    async def test_unmarked_medical_leak_discards_draft_and_routes_to_clean_chat(self):
        from mediZJ.core.llm_client import LLMResponse

        client = AsyncMock()
        client.chat_with_tools_stream.return_value = LLMResponse(
            "抱歉让你久等，请立即打120前往有产科的医院平卧。", [], "stop"
        )
        client.chat.return_value = json.dumps(
            {"intent": "others", "confidence": 0.9, "reason": "仅抱怨速度"}, ensure_ascii=False
        )
        chunks = []
        result = await IntentClassifier(client).classify_or_answer("你回复太慢了", [], chunks.append)
        assert result.intent == "others"
        assert result.source == "llm"
        assert result.reply == ""
        assert chunks == []

    async def test_unmarked_medical_question_stays_medical_via_json_gate(self):
        from mediZJ.core.llm_client import LLMResponse

        client = AsyncMock()
        client.chat_with_tools_stream.return_value = LLMResponse("建议多喝水观察。", [], "stop")
        client.chat.return_value = json.dumps(
            {"intent": "medical", "confidence": 0.95, "reason": "症状咨询"}, ensure_ascii=False
        )
        chunks = []
        result = await IntentClassifier(client).classify_or_answer("发烧39度怎么办", [], chunks.append)
        assert result.intent == "medical"
        assert result.source == "llm"
        assert result.reply == ""
        assert chunks == []

    async def test_unmarked_urgent_question_skips_json_recovery(self):
        from mediZJ.core.llm_client import LLMResponse

        client = AsyncMock()
        client.chat_with_tools_stream.return_value = LLMResponse("请尽快处理。", [], "stop")
        chunks = []
        result = await IntentClassifier(client).classify_or_answer(
            "我现在羊水破了 要生娃了", [], chunks.append
        )
        assert result.intent == "medical"
        assert result.source == "fallback"
        assert result.reply == ""
        assert chunks == []
        client.chat.assert_not_awaited()

    async def test_chat_reasoning_effort_defaults_to_none_and_respects_override(self, mock_llm_client):
        from mediZJ.swarm.lead_agent import LeadAgent

        create_mock = AsyncMock(
            return_value=make_mock_openai_response(content=json.dumps({"intent": "others", "confidence": 0.9}))
        )
        mock_llm_client.client.chat.completions.create = create_mock
        await IntentClassifier(mock_llm_client).classify("今天天气不错")
        assert create_mock.await_args.kwargs["reasoning_effort"] == "none"

        lead_client = AsyncMock()
        lead_client.chat.return_value = "你好！"
        await LeadAgent(lead_client).chat_reply("你好")
        assert lead_client.chat.await_args.kwargs["reasoning_effort"] == "none"

        custom_lead = LeadAgent(lead_client)
        custom_lead.chat_reasoning_effort = "high"
        await custom_lead.chat_reply("你好")
        assert lead_client.chat.await_args.kwargs["reasoning_effort"] == "high"
