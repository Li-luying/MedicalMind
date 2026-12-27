"""真实 SupervisorGraph 与问卷断点，模拟模型、知识库和 QQ 的网络边界。"""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from loguru import logger

from mediZJ.api.services import qq_consultation as consult
from mediZJ.api.services.qq_bot_service import QQBotService, verify_callback
from mediZJ.api.services.qq_bot_store import QQBotStore
from mediZJ.api.services.qq_group_policy import choose_member_turn
from mediZJ.api.services.qq_questionnaire import (
    EmergencyAnswer,
    GroupQuestionnaire,
    InvalidQuestionnaire,
)
from mediZJ.api.services.session_runtime import get_runtime
from mediZJ.core.llm_client import LLMResponse, ToolCall
from mediZJ.swarm import swarm_coordinator as swarm
from mediZJ.trace.context import _current_trace_id, get_current_trace_id
from tests.test_api.test_qq_bot import ACK, GROUP, event, init, normal, set_mode, signed

QUESTIONS = """<questions>
<question header="持续时间" type="input"><text>症状持续多久了？</text></question>
<question header="伴随症状" type="multi"><text>还有哪些症状？</text>
<suggest>咳嗽</suggest><suggest>乏力</suggest><suggest>胸痛</suggest></question>
</questions>"""


def response(content="", *, tool=None):
    return LLMResponse(
        content=content,
        tool_calls=[tool] if tool else [],
        finish_reason="tool_calls" if tool else "stop",
    )


def questionnaire(xml=QUESTIONS):
    return response(tool=ToolCall("q", "question_for_user", {"questionnaire": xml}))


def plan(*agents):
    return response(
        json.dumps(
            {
                "subtasks": [
                    {
                        "id": str(i),
                        "description": "分析症状，提供就医建议",
                        "type": "general",
                        "assigned_agent": agent,
                    }
                    for i, agent in enumerate(agents)
                ]
            },
            ensure_ascii=False,
        )
    )


@pytest.fixture
def isolated(monkeypatch):
    llm = Mock()
    llm.chat_with_tools_stream = AsyncMock()
    llm.chat_with_tools_retry = AsyncMock()
    llm.chat = AsyncMock()
    monkeypatch.setattr(swarm, "LLMClient", Mock(return_value=llm))
    # 不允许在构造阶段触碰网站的任何记忆存储，即使只是读取。
    blocked = Mock(side_effect=AssertionError("群问诊不应调用个人记忆或网站追踪"))
    for name in (
        "ShortTermMemory",
        "LongTermMemory",
        "PersonalProfile",
        "SessionSummaryManager",
    ):
        monkeypatch.setattr(swarm, name, blocked)
    for name in ("_save_long_term_memory", "_save_session_summary", "_init_trace"):
        monkeypatch.setattr(swarm.SwarmCoordinator, name, blocked)
    yield llm
    blocked.assert_not_called()


@pytest.mark.asyncio
async def test_real_interactive_graph_preserves_answers_in_only_this_consultation(
    isolated,
):
    llm = isolated.chat_with_tools_stream
    llm.side_effect = [
        questionnaire(),
        response("无需额外信息"),
        plan("consultation_agent"),
        response("<!--final-->**请注意观察**，症状加重请就医。"),
        response("<!--final-->需要结合之前的持续时间判断。"),
    ]
    session = consult.Consultation()
    first = await session.answer("我最近胃疼恶心，请帮忙判断")
    assert "持续多久" in first and "1/2" in first
    runtime = session.runtime
    assert runtime and get_runtime(runtime.session_id) is None
    coordinator = runtime.coordinator
    registry = coordinator._tool_registry
    assert registry.get("search_knowledge")
    assert not set(registry.get_skill_names()) & {
        "search-history",
        "search-similar-cases",
        "deep-research",
    }
    worker = coordinator.get_worker("consultation_agent")
    assert "search-history" not in worker._format_skills_catalog()
    assert not (await worker.execute_tool("search_history", {}))["success"]
    assert not (await registry.execute("activate_skill", name="search-history"))[
        "success"
    ]
    assert "2/2" in await session.answer("三天了")
    assert session.runtime is runtime
    assert "2/2" in await session.answer("重发问卷")
    assert "没有识别" in await session.answer("Z")
    assert llm.await_count == 1
    result = await session.answer("A、B")
    assert "请注意观察" in result and "**" not in result and "不能替代" in result
    assert session.runtime is None and session.form is None
    assert len(session.history) == 2
    assert "持续时间: 三天了" in session.history[0]["content"]
    assert "伴随症状: 咳嗽, 乏力" in session.history[0]["content"]
    worker_prompt = str(llm.await_args.kwargs["messages"])
    assert "三天了" in worker_prompt and "咳嗽, 乏力" in worker_prompt
    assert "417 健康管家" in worker_prompt
    followup = await session.answer("胃疼还要注意什么")
    assert "之前的持续时间" in followup and "三天了" in str(
        llm.await_args.kwargs["messages"]
    )
    assert len(session.history) == 4
    assert get_runtime(runtime.session_id) is None
    session.close()
    assert not session.history and not await session.answer("再问一次")


class Group:
    """通过真实配置及签名入口发消息；只有平台 token 与发送接口使用 MockTransport。"""

    def __init__(self, directory):
        self.sent = []
        self.fail = False
        self.bot = QQBotService(
            QQBotStore(directory),
            AsyncMock(return_value="单条答复"),
            transport=httpx.MockTransport(self.transport),
        )
        init(self.bot)
        self.cfg = set_mode(self.bot)
        self.count = 0

    def transport(self, request):
        if request.url.path == "/app/getAppAccessToken":
            return httpx.Response(
                200, json={"access_token": "fake", "expires_in": 7200}
            )
        assert request.url.path == f"/v2/groups/{GROUP}/messages"
        self.sent.append(json.loads(request.content))
        if self.fail:
            return httpx.Response(503)
        return httpx.Response(200, json={"id": f"receipt-{len(self.sent)}"})

    async def send(
        self, member, text, *, msg_id=None, at=False, group=GROUP, drain=True, **fields
    ):
        self.count += 1
        ident = msg_id or f"in-{self.count}"
        msg = event(ident, content=text) if at else normal(text, ident)
        msg["d"].update(author={"member_openid": member}, group_openid=group, **fields)
        req = signed(self.cfg.app_secret, msg)
        assert (
            await self.bot.receive(
                self.cfg, verify_callback(self.cfg, req["headers"], req["content"])
            )
            == ACK
        )
        if drain:
            await self.drain()
        return "".join(row["content"] for row in self.sent if row["msg_id"] == ident)

    async def drain(self):
        await asyncio.gather(*self.bot._pending, return_exceptions=True)


@pytest.fixture
async def group(tmp_path):
    room = Group(tmp_path / "bot")
    yield room
    await room.bot.stop()


A, B = "member_alpha", "member_beta"


@pytest.mark.asyncio
async def test_signed_two_members_repeat_delivery_social_and_exit(group, isolated):
    async def model(**kwargs):
        if kwargs.get("response_format"):
            return plan("consultation_agent")
        if "question_for_user" in str(kwargs.get("tools")):
            if "已收集信息" in kwargs["messages"][-1]["content"]:
                return response("无需额外信息")
            return questionnaire()
        return response("<!--final-->请观察症状变化，必要时就医。")

    llm = isolated.chat_with_tools_stream
    llm.side_effect = model
    assert "单条答复" == await group.send(A, "最近胃疼怎么办")
    assert not group.bot.consultations._items
    assert "已为你开启" in await group.send(A, "４１７，开始问诊", msg_id="start-a")
    assert not await group.send(B, "A")
    assert not await group.send(A, "开始问诊", group="other_group")
    assert not llm.called
    assert "持续多久" in await group.send(A, "我肚子疼，左侧不舒服")
    assert "持续多久" in await group.send(B, "开始问诊 我总是头疼", at=True)
    assert len(group.bot.consultations._items) == 2
    await group.send(A, "417 开始问诊", msg_id="start-a")
    assert len([row for row in group.sent if row["msg_id"] == "start-a"]) == 1
    assert not await group.send(A, "今天开会", mentions=[{"member_openid": B}])
    assert await group.send(A, "417 帮我写代码") == "单条答复"
    assert not await group.send(A, "/绑定 abcdef123456")
    assert "伴随" not in await group.send(A, "查看问卷")
    assert "2/2" in await group.send(A, "十三天又5小时", msg_id="duration")
    assert "2/2" in await group.send(B, "两周零7小时")
    await group.send(A, "十三天又5小时", msg_id="duration")
    assert "2/2" in await group.send(A, "417 重复问题")
    assert llm.await_count == 2
    await asyncio.gather(group.send(A, "A"), group.send(B, "B"))
    calls = [str(c.kwargs["messages"]) for c in llm.await_args_list]
    assert any("十三天又5小时" in c and "伴随症状: 咳嗽" in c for c in calls)
    assert any("两周零7小时" in c and "伴随症状: 乏力" in c for c in calls)
    for prompt in calls:
        assert not ("十三天又5小时" in prompt and "两周零7小时" in prompt)
        assert not any(
            value in prompt for value in ("帮我写代码", "今天开会", A, B, GROUP)
        )
    sessions = list(group.bot.consultations._items.values())
    assert all(len(s.history) == 2 for s in sessions)
    assert "清除" in await group.send(A, "结束问诊")
    assert not sessions[0].history and sessions[1].history
    assert "已为你开启" in await group.send(B, "重新问诊")
    assert not sessions[1].history
    assert not any(
        value.encode() in group.bot.store.db.read_bytes()
        for value in ("十三天又5小时", "两周零7小时", A, B)
    )
    assert "清除" in await group.send(B, "417 退出问诊")
    assert not group.bot.consultations._items


@pytest.mark.asyncio
async def test_stop_inflight_cancels_and_never_sends_late_answer(group, isolated):
    ready, cancelled = asyncio.Event(), asyncio.Event()

    async def blocked(**kwargs):
        ready.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    isolated.chat_with_tools_stream.side_effect = blocked
    await group.send(A, "417 开始问诊")
    await group.send(A, "我头疼", drain=False)
    await asyncio.wait_for(ready.wait(), 3)
    await group.send(A, "417 昨天开始", drain=False)
    assert "结束" in await group.send(A, "结束问诊")
    assert cancelled.is_set() and not group.bot.consultations._items
    assert len(group.sent) == 2


@pytest.mark.asyncio
async def test_emergency_option_privacy_and_no_unseen_checkpoint(group, isolated):
    llm = isolated.chat_with_tools_stream
    llm.side_effect = [questionnaire(), questionnaire()]
    assert "持续多久" in await group.send(A, "417 开始问诊 我头疼")
    assert "2/2" in await group.send(A, "跳过")
    assert "急诊" in await group.send(A, "C")
    assert not group.bot.consultations._items and llm.await_count == 1
    assert (
        not await group.send(A, "417 开始问诊 请联系我13800000000")
        or not group.bot.consultations._items
    )
    assert not group.bot.consultations._items
    await group.send(B, "417 开始问诊")
    group.fail = True
    await group.send(B, "头痛并且恶心")
    assert not group.bot.consultations._items and llm.await_count == 2
    group.fail = False
    assert not await group.send(B, "A")
    assert not group.bot.consultations._items


@pytest.mark.asyncio
async def test_mention_only_ttl_capacity_and_stop(monkeypatch, group, isolated):
    group.cfg = set_mode(group.bot, "mention")
    monkeypatch.setattr(consult, "IDLE_SECONDS", 0.05)
    monkeypatch.setattr(consult, "MAX_SESSIONS", 1)
    assert not await group.send(A, "开始问诊")
    assert "每次 @ 我" in await group.send(A, "开始问诊", at=True)
    session = next(iter(group.bot.consultations._items.values()))
    assert "人数较多" in await group.send(B, "开始问诊", at=True)
    assert not await group.send(A, "结束问诊")
    await asyncio.sleep(0.09)
    assert session.closed and not group.bot.consultations._items
    await group.send(B, "开始问诊", at=True)
    await group.bot.stop()
    assert not group.bot.consultations._items


@pytest.mark.asyncio
async def test_real_swarm_two_workers_and_synthesis_share_only_current_turn(isolated):
    observed = []

    async def run(**kwargs):
        msgs = kwargs["messages"]
        if "question_for_user" in str(kwargs.get("tools")):
            return response("无需额外信息")
        if kwargs.get("response_format"):
            return plan("consultation_agent", "diagnostic_agent")
        if (
            len(msgs) == 2
            and "417 健康管家" in msgs[0]["content"]
            and "分析结果" in str(msgs[1])
        ):
            observed.append("synthesis")
            return response("综合建议，请注意症状变化。")
        if not kwargs.get("tools"):
            observed.append("synthesis")
            return response("综合建议，请注意症状变化。")
        observed.append("worker")
        return response("<!--final-->专科分析建议。")

    isolated.chat_with_tools_stream.side_effect = run
    isolated.chat.return_value = "综合建议，请注意症状变化。"
    isolated.chat_with_tools_retry.return_value = response("专科分析建议。")
    session = consult.Consultation()
    result = await session.answer("头痛伴恶心，需要检查什么以及怎样护理？")
    assert "综合建议" in result
    assert observed.count("worker") + isolated.chat_with_tools_retry.await_count == 2
    assert len(session.history) == 2


@pytest.mark.asyncio
async def test_knowledge_references_kept_and_history_bounded(isolated, monkeypatch):
    lookup = AsyncMock(
        return_value={
            "answer": "资料摘要",
            "references": [
                {
                    "doc_id": "ref1",
                    "index": 1,
                    "filename": "睡眠科普资料",
                    "content": "知识库片段",
                },
                {
                    "doc_id": "ref2",
                    "index": 2,
                    "filename": "未用资料",
                    "content": "其他知识",
                },
            ],
        }
    )
    monkeypatch.setattr(
        swarm,
        "discover_skills",
        lambda root: [
            {
                "name": "search-knowledge",
                "metadata": {"instructions": "使用本地资料，按编号标注来源。"},
                "tool_functions": {"search_knowledge": lookup},
            }
        ],
    )
    isolated.chat_with_tools_stream.return_value = response(
        "<!--final-->规律作息可以参考[1]。"
    )
    session = consult.Consultation()
    answer = await session.answer("怎样改善睡眠质量")
    lookup.assert_awaited_once()
    assert (
        "睡眠科普资料" in answer
        and "未用资料" not in answer
        and "知识库片段" not in answer
    )
    for i in range(5):
        await session.answer(f"睡眠问题怎样注意第{i}项")
    assert len(session.history) == 8
    assert "第1项" in session.history[0]["content"]
    session.close()


@pytest.mark.asyncio
async def test_progress_sequence_cancel_trace_and_log_privacy(
    group, isolated, monkeypatch
):
    from mediZJ.api.services import qq_bot_service

    monkeypatch.setattr(qq_bot_service, "_PROGRESS_AFTER", 0.01)
    logs = []
    sink = logger.add(lambda message: logs.append(str(message)))
    token = _current_trace_id.set("website-trace-test")
    personal = "本轮合成内容_私有信息"
    seen = []

    async def delayed(**kwargs):
        seen.append(get_current_trace_id())
        logger.warning("model {}", personal)
        if kwargs.get("on_reasoning_token"):
            kwargs["on_reasoning_token"]("这是一段内部分析，不应递送")
        if kwargs.get("response_format"):
            return plan("consultation_agent")
        if "question_for_user" in str(kwargs.get("tools")):
            await asyncio.sleep(0.045)
            return response("无需额外信息")
        return response("<!--final-->" + "示例答复。" * 172 + "最后保留就医提示。")

    isolated.chat_with_tools_stream.side_effect = delayed
    try:
        result = await group.send(A, "417 开始问诊 我头疼" + personal)
        assert get_current_trace_id() == "website-trace-test"
        logger.info("网站日志正常保留")
    finally:
        _current_trace_id.reset(token)
        logger.remove(sink)
    assert seen and not any(seen)
    assert personal not in "".join(logs) and "网站日志正常保留" in "".join(logs)
    assert "内部分析" not in result and "最后保留就医提示" in result
    assert any(x in group.sent[0]["content"] for x in ("核对症状", "正在分析"))
    assert len(group.sent) == 3
    assert [m["msg_seq"] for m in group.sent] == [1, 2, 3]
    assert len({m["msg_id"] for m in group.sent}) == 1
    assert len({m["content"][:9] for m in group.sent}) == 1
    assert all(len(m["content"]) <= 760 for m in group.sent)


@pytest.mark.asyncio
async def test_malformed_or_sensitive_question_aborts_and_shows_no_payload(
    group, isolated
):
    isolated.chat_with_tools_stream.return_value = questionnaire(
        QUESTIONS.replace("症状持续多久了", "请发姓名和电话")
    )
    result = await group.send(A, "417 开始问诊 咳嗽怎么办")
    assert "不适合" in result and "请发姓名和电话" not in result
    assert not group.bot.consultations._items


@pytest.mark.asyncio
async def test_runtime_errors_cancel_and_rollback_private_state(group, monkeypatch):
    monkeypatch.setattr(
        consult.SessionRuntime,
        "advance",
        AsyncMock(side_effect=TimeoutError("不应外发")),
    )
    reply = await group.send(A, "417 开始问诊 我头痛")
    assert "重试" in reply and "不应外发" not in reply
    assert not group.bot.consultations._items


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"questions": []},
        {"questions": [None]},
        {"questions": [{"type": "input", "text": "姓名是什么？"}]},
        {
            "questions": [
                {
                    "type": "enum",
                    "text": "何时发作？",
                    "options": [{"label": "<think>"}],
                }
            ]
        },
        {
            "questions": [
                {"type": "enum", "text": "什么时候？", "options": [{"label": "A"}] * 13}
            ]
        },
        {"questions": [{"type": "unknown", "text": "类型未知"}]},
        {"questions": [{"type": "input", "text": "https://example.invalid"}]},
    ],
)
def test_reject_untrusted_forms(data):
    with pytest.raises(InvalidQuestionnaire):
        GroupQuestionnaire.parse(data)


def test_option_mapping_and_emergency_from_question():
    def form(title="有哪些反应？", kind="enum"):
        return GroupQuestionnaire.parse(
            {
                "questions": [
                    {
                        "type": kind,
                        "text": title,
                        "options": [
                            {"label": "有"},
                            {"label": "没有"},
                            {"label": "其他", "description": "呼吸困难"},
                        ],
                    },
                ]
            }
        )

    item = form().current
    assert item.decode("２") == "没有"
    assert item.decode("不清楚") == "不清楚"
    assert item.decode("跳过") == "未回答"
    assert item.decode("A，B") is None
    assert item.decode("") is None
    assert form(kind="multi").current.decode("a+b和A") == ["有", "没有"]
    with pytest.raises(EmergencyAnswer):
        form("现在有胸痛吗？").submit("A")
    with pytest.raises(EmergencyAnswer):
        form().submit("C")


def test_reply_chunks_keep_all_content_and_stop_excess():
    assert consult.plain_text("## **标题**\n\n\n正文") == "标题\n\n正文"
    text = "甲" * 440 + "。" + "乙" * 1480 + "。" + "尾" * 150
    parts = consult.reply_parts(text)
    assert len(parts) <= 4 and all(len(part) <= 760 for part in parts)
    assert "".join(p.split(" ", 1)[1] for p in parts) == text
    for text in (" ", "甲" * 3300):
        with pytest.raises(ValueError):
            consult.reply_parts(text)


@pytest.mark.parametrize(
    ("text", "active", "expected"),
    [
        ("417 开始问诊", False, "start"),
        ("我听说开始问诊有用", False, None),
        ("开始问诊", False, "start"),
        ("请大家不要回复", True, None),
        ("417 /结束问诊", True, "end"),
        ("三天了", False, None),
        ("三天了", True, "consult"),
        ("A", False, None),
        ("417 写首诗", True, "direct"),
        ("晚上一起来打游戏吗", True, "chat"),
        ("早上好", True, "chat"),
        ("那饮食上要注意什么", True, "consult"),
        ("417 我呼吸困难", True, "urgent"),
    ],
)
def test_only_intentional_turns_continue(text, active, expected):
    picked = choose_member_turn(text, mode="lively", addressed=False, active=active)
    assert (picked[0] if picked else None) == expected


@pytest.mark.parametrize(
    ("title", "answer"),
    [
        ("疼痛的部位是哪里？", "肚脐周围"),
        ("具体是哪儿？", "右下腹"),
        ("什么时候加重？", "吃完饭以后"),
        ("是哪种感觉？", "隐隐的"),
        ("体温有多少度？", "大约38.5°C"),
        ("症状出现多久了？", "大概三天"),
        ("是否有其他症状？", "没有其他明显不舒服的情况"),
    ],
)
def test_short_free_answers_match_pending_question(title, answer):
    form = GroupQuestionnaire.parse({"questions": [{"type": "input", "text": title}]})
    for body in ("今天开会吗", "晚上好", "今晚一起打游戏", "早上起来上班"):
        result = choose_member_turn(
            body,
            mode="lively",
            addressed=False,
            active=True,
            short_answer=form.accepts_short_reply,
        )
        assert not result or result[0] != "consult"
    picked = choose_member_turn(
        answer,
        mode="lively",
        addressed=False,
        active=True,
        short_answer=form.accepts_short_reply,
    )
    assert picked and picked[0] == "consult"


@pytest.mark.asyncio
async def test_ambiguous_direct_turn_uses_current_message_only_before_medical_route(
    group, isolated, monkeypatch
):
    from mediZJ.api.services import qq_group_reply

    classifier = Mock()
    classifier.chat = AsyncMock(side_effect=["<!--final-->408", "[[MEDICAL]]"])
    monkeypatch.setattr(qq_group_reply, "LLMClient", lambda: classifier)
    await group.send(A, "417 开始问诊")
    session = next(iter(group.bot.consultations._items.values()))
    session.history = (
        {"role": "user", "content": "问诊的唯一线索"},
        {"role": "assistant", "content": "已回答"},
    )
    timer = session.timer
    answer = await group.send(A, "417 24乘以17等于多少")
    assert answer == "408" and len(session.history) == 2 and session.timer is timer
    assert "问诊的唯一线索" not in str(classifier.chat.await_args)
    assert not isolated.chat_with_tools_stream.called
    isolated.chat_with_tools_stream.return_value = questionnaire()
    result = await group.send(A, "417 我好像有点不对劲")
    assert "持续多久" in result and session.timer is not timer
    assert "问诊的唯一线索" in str(isolated.chat_with_tools_stream.await_args)
