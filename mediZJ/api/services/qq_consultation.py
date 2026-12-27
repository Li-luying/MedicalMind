"""本人主动开启的临时问诊。与网页共享问诊图，生命周期只属于本次 QQ 对话。"""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from loguru import logger

from mediZJ.api.services.chat_progress import ChatProgress
from mediZJ.api.services.qq_group_policy import contains_private, emergency
from mediZJ.api.services.qq_group_reply import (
    EMERGENCY_REPLY,
    PRIVATE_REPLY,
    public_answer,
    group_reply,
)
from mediZJ.api.services.qq_questionnaire import (
    EmergencyAnswer,
    GroupQuestionnaire,
    InvalidQuestionnaire,
)
from mediZJ.api.services.session_runtime import SessionRuntime
from mediZJ.core.questionnaire_manager import QuestionnaireManager
from mediZJ.core.stream_token_router import strip_final_marker
from mediZJ.swarm.events import Event, EventType
from mediZJ.swarm.swarm_coordinator import SwarmCoordinator

IDLE_SECONDS = 30 * 60
MAX_SESSIONS = 24
_MAX_PAIRS = 4
_STEPS = {
    "clarify": "我正在核对症状，看看还需要补充哪些信息。",
    "decompose": "我正在整理你补充的信息，分析要重点关注的问题。",
    "search": "我正在查阅医学知识库。",
    "consult": "我正在整理可行的健康建议。",
    "assess": "我正在评估需要留意的风险。",
    "research": "我正在核对医学资料。",
    "synthesize": "我正在汇总分析和就医建议。",
    "compose": "我正在整理答复。",
}
_START = (
    "已为你开启 MedicalMind 临时问诊。问答全群可见，请不要发姓名、病历或联系方式。"
    "仅本次问诊会把你前几轮的问答一并交给模型，30 分钟未继续就清除，也可发送「结束问诊」。"
)
END_REPLY = "已结束临时问诊，本站已清除本次上下文。群里已经发出的消息仍然可见。"
ERROR_REPLY = "这次问诊暂时没能完成，已清除本次上下文。可发送「417 开始问诊」重试。如有紧急不适，请直接就医。"
_INVALID_FORM = "这份问卷不适合在公开群里填写，已结束本次问诊。请在私人环境下咨询医生。"


def plain_text(value: str) -> str:
    """QQ 纯文本保留标题和引用编号，移除网页标记。"""
    value = strip_final_marker(value)
    value = re.sub(r"^\s*#{1,6}\s+", "", value, flags=re.M)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\n{3,}", "\n\n", value).strip()


def reply_parts(text: str, *, limit: int = 760) -> list[str]:
    """在自然边界拆分已校验的长答复，限制被动消息数量。"""
    if not text.strip() or limit < 32:
        raise ValueError("QQ 回复无效")
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    room = limit - 8
    while len(text) > room:
        # 优先整句，但给余下的文本留足空间，最多四段。
        low = max(room // 2, len(text) - (3 - len(pieces)) * room)
        boundary = max(text.rfind(c, low, room) for c in ("\n", "。", "！", "？", "；"))
        end = boundary + 1 if boundary != -1 else room
        pieces.append(text[:end].rstrip())
        text = text[end:].lstrip()
        if len(pieces) >= 4:
            raise ValueError("QQ 回复过长")
    pieces.append(text)
    return [f"({i}/{len(pieces)}) {part}" for i, part in enumerate(pieces, 1)]


@dataclass(repr=False)
class Consultation:
    """仅保存本人的已完成问答与至多一个正在等待的图。成功回复后才允许下一步。"""

    label: str = field(default_factory=lambda: uuid.uuid4().hex[:4].upper())
    progress: ChatProgress = field(default_factory=ChatProgress)
    status: str = ""
    # 未确定意图的点名提问可能只是闲聊，不应延长问诊或追加问诊标签。
    participating: bool = True
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    history: tuple[dict[str, str], ...] = ()
    runtime: SessionRuntime | None = None
    form: GroupQuestionnaire | None = None
    closed: bool = False
    timer: asyncio.TimerHandle | None = None
    jobs: set[asyncio.Task] = field(default_factory=set)

    def close(self) -> None:
        self.closed = True
        self.history = ()
        self.runtime = self.form = None
        if self.timer:
            self.timer.cancel()
            self.timer = None

    def _event(self, event: Event) -> None:
        # 和网页共用进度白名单。工具参数、内部分析和未校验的草稿绝不能投递。
        if event.type == EventType.AGENT_QUESTIONNAIRE:
            self.form = GroupQuestionnaire.parse(event.data["questionnaire_data"])
        elif event.type != EventType.AGENT_CONTENT_DELTA:
            step = self.progress.observe(
                event.type.value,
                {"source_agent": event.source_agent, "data": event.data},
            )
            if step and step["stage"] in _STEPS:
                self.status = _STEPS[step["stage"]]

    async def answer(
        self,
        question: str,
        *,
        start: bool = False,
        mention_only: bool = False,
        classify: bool = False,
    ) -> str:
        if self.closed:
            return ""
        self.status = ""
        self.participating = True
        if emergency(question):
            self.close()
            return EMERGENCY_REPLY
        if contains_private(question):
            return PRIVATE_REPLY
        if not question:
            return (
                _START
                + "\n"
                + ("请每次 @ 我并" if mention_only else "请")
                + "描述哪里不舒服、持续多久了。"
            )
        if question in ("重复问题", "重发问卷", "查看问卷"):
            return (
                self.form.display()
                if self.form
                else "目前没有待答问卷，请描述症状或继续追问。"
            )
        try:
            with logger.contextualize(qq_private=True):
                if classify and not self.form:
                    self.participating = False
                    text = await group_reply(question, on_medical=self._advance)
                else:
                    text = await self._advance(question)
        except EmergencyAnswer:
            self.close()
            return EMERGENCY_REPLY
        except InvalidQuestionnaire:
            self.close()
            return _INVALID_FORM
        if self.form and mention_only:
            text += "\n请 @ 我回答。"
        return (_START + "\n" if start else "") + text

    async def _advance(self, question: str) -> str:
        self.participating = True
        answers: dict[str, Any] | None = None
        if self.form:
            next_prompt = self.form.submit(question)
            if next_prompt:
                return next_prompt
            answers, self.form = self.form.answers, None
        else:
            coordinator = SwarmCoordinator(
                questionnaire_manager=QuestionnaireManager(),
                defer_medical=True,
                temporary_history=self.history,
                event_callback=self._event,
            )
            self.runtime = SessionRuntime.create(
                coordinator,
                question,
                {},
                uuid.uuid4().hex,
                datetime.now(),
                self._event,
            )
        runtime = self.runtime
        if runtime is None:
            raise InvalidQuestionnaire
        self.status = "我正在分析你的问题，请稍等。"
        self.progress = ChatProgress()
        state = await runtime.advance(answers)
        if self.closed:
            return ""
        if state.get("_interrupted"):
            if not self.form:
                raise InvalidQuestionnaire
            return self.form.display()

        # 仅保留用户可见的最终内容。问卷答案随原始问题保留，保证后续追问能利用已确认信息。
        self.runtime = self.form = None
        raw = plain_text(state.get("final_answer") or "")
        answer = public_answer(raw, medical=True, consultation=True)
        if not raw or not answer.startswith(raw):
            return answer
        prompt = runtime.initial_state["question"]
        if state.get("collected_info"):
            prompt += "\n本轮补充信息\n" + str(state["collected_info"])[:1800]
        self.history = (
            *self.history,
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": raw},
        )[-2 * _MAX_PAIRS :]
        return answer + "\n可继续追问，或发送「结束问诊」。"


class ConsultationPool:
    """单进程内隔离每个群成员。定时器即使没有下一条消息也会主动释放断点。"""

    def __init__(self) -> None:
        self._items: dict[str, Consultation] = {}

    def get(self, key: str) -> Consultation | None:
        return self._items.get(key)

    def start(self, key: str) -> Consultation | None:
        self.end(key)
        if len(self._items) >= MAX_SESSIONS:
            return None
        session = self._items[key] = Consultation()
        self.renew(key, session)
        return session

    def renew(self, key: str, session: Consultation) -> None:
        if self.get(key) is not session:
            return
        if session.timer:
            session.timer.cancel()
        session.timer = asyncio.get_running_loop().call_later(
            IDLE_SECONDS, self.end, key, session
        )

    def end(self, key: str, expected: Consultation | None = None) -> bool:
        session = self.get(key)
        if not session or (expected is not None and expected is not session):
            return False
        del self._items[key]
        session.close()
        for task in session.jobs:
            if task is not asyncio.current_task():
                task.cancel()
        return True

    def clear(self) -> None:
        for key in tuple(self._items):
            self.end(key)
