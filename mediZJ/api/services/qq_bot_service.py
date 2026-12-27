"""QQ 官方 Webhook。只有签名有效、已绑定并启用的群消息可以触发被动回复。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from contextvars import Context
from dataclasses import dataclass

import httpx
from loguru import logger
from nacl.exceptions import BadSignatureError
from nacl.signing import SigningKey

from mediZJ.api.services.qq_bot_store import OPENID_PATTERN, QQBotStore, QQSettings
from mediZJ.api.services.qq_consultation import (
    END_REPLY,
    ERROR_REPLY,
    Consultation,
    ConsultationPool,
    reply_parts,
)
from mediZJ.api.services.qq_group_policy import (
    Trigger,
    auto_cooldown,
    choose_member_turn,
)
from mediZJ.api.services.qq_group_reply import group_reply

_API = "https://api.bot.qq.com"
_ACK = {"op": 12, "d": 0}
_MAX_PENDING = 3
_PROGRESS_AFTER = 5.0
_AT = "GROUP_AT_MESSAGE_CREATE"
_GROUP = "GROUP_MESSAGE_CREATE"
_MENTION = re.compile(r"<@!?[A-Za-z0-9_-]+>")


def _fresh(value: str) -> bool:
    return (
        bool(re.fullmatch(r"[0-9]{10}", value)) and abs(time.time() - int(value)) <= 300
    )


def verify_callback(
    config: QQSettings, headers: Mapping[str, str], body: bytes
) -> dict:
    """使用原始请求体验签。平台的 OP 13 只签受限的随机串，不能用其签发事件。"""
    app_id = headers.get("x-bot-appid")
    if not config.app_secret or (app_id is not None and app_id != config.app_id):
        raise PermissionError
    seed = (config.app_secret.encode() * 32)[:32]
    key = SigningKey(seed)
    timestamp = headers.get("x-signature-timestamp", "")
    signature = headers.get("x-signature-ed25519", "")
    if timestamp or signature:
        if not _fresh(timestamp) or not re.fullmatch(r"[a-fA-F0-9]{128}", signature):
            raise PermissionError
        try:
            key.verify_key.verify(timestamp.encode() + body, bytes.fromhex(signature))
        except BadSignatureError:
            raise PermissionError from None

    event = json.loads(body)
    if not isinstance(event, dict) or type(event.get("op")) is not int:
        raise ValueError
    if event["op"] == 13:
        if not signature and app_id != config.app_id:
            raise PermissionError
        data = event.get("d")
        if not isinstance(data, dict):
            raise ValueError
        token, event_ts = data.get("plain_token"), str(data.get("event_ts", ""))
        if (
            not _fresh(event_ts)
            or not isinstance(token, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", token)
        ):
            raise PermissionError
        signed = key.sign((event_ts + token).encode()).signature.hex()
        return {"plain_token": token, "signature": signed}
    if not signature:
        raise PermissionError
    return event


@dataclass(frozen=True, repr=False)
class _Turn:
    key: str
    message_id: str
    trigger: Trigger
    question: str
    session: Consultation | None = None


class QQBotService:
    def __init__(
        self,
        store: QQBotStore,
        reply: Callable[[str], Awaitable[str]] = group_reply,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.store = store
        self._reply = reply
        self._transport = transport
        self._pending: set[asyncio.Task] = set()
        self._auto: dict[str, asyncio.Task] = {}
        self._admission = asyncio.Lock()
        self.consultations = ConsultationPool()
        self._token_lock = asyncio.Lock()
        self._token = ""
        self._revision = -1
        self._expires = 0.0

    async def stop(self) -> None:
        self._token = ""
        self.consultations.clear()
        jobs = tuple(self._pending)
        for task in jobs:
            task.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)

    async def receive(self, cfg: QQSettings, event: dict) -> dict:
        if "op" not in event:  # 仅 verify_callback 生成的 OP 13 回复
            return event
        kind = event.get("t")
        if event.get("op") != 0 or kind not in (_AT, _GROUP):
            return _ACK
        data = event.get("d")
        if not isinstance(data, dict):
            return _ACK
        group, msg_id, content = (
            data.get("group_openid"),
            data.get("id"),
            data.get("content"),
        )
        # 普通消息不接受绑定指令，未启用或来自别的群直接丢弃，甚至不做文本分类。
        if not isinstance(group, str) or not re.fullmatch(OPENID_PATTERN, group):
            return _ACK
        if kind == _GROUP and (cfg.reply_mode == "mention" or not cfg.allows(group)):
            return _ACK
        author = data.get("author")
        if not isinstance(author, dict) or author.get("bot") or author.get("is_bot"):
            return _ACK
        member = author.get("member_openid")
        if (
            not isinstance(member, str)
            or not re.fullmatch(OPENID_PATTERN, member)
            or member == cfg.app_id
            or not isinstance(msg_id, str)
            or not 1 <= len(msg_id) <= 512
            or not isinstance(content, str)
            or data.get("attachments")
            or len(content) > 1500
        ):
            return _ACK
        # 普通事件也可能附带 is_you。不要把叫别人的消息当作向自己提问。
        mentions = data.get("mentions") or []
        if not isinstance(mentions, list) or not all(
            isinstance(m, dict) for m in mentions
        ):
            return _ACK
        addressed = kind == _AT or any(m.get("is_you") is True for m in mentions)
        if not addressed:
            if mentions:
                return _ACK
            addressed = bool(re.match(rf"^\s*<@!?{re.escape(cfg.app_id)}>", content))
        question = (_MENTION.sub("", content) if addressed else content).strip()
        if question.startswith("/绑定"):
            match = re.fullmatch(r"/绑定\s+([0-9a-f]{12})", question)
            if kind == _AT and match and not cfg.enabled:
                await asyncio.to_thread(
                    self.store.accept_binding, cfg.revision, group, match[1]
                )
            return _ACK
        if not cfg.allows(group):
            return _ACK
        key = hashlib.sha256(
            f"{cfg.revision}\0{cfg.app_id}\0{group}\0{member}".encode()
        ).hexdigest()
        # 按到达顺序完成去重和登记。模型及 QQ 网络请求均在锁外执行。
        async with self._admission:
            existing = self.consultations.get(key)
            turn = choose_member_turn(
                question,
                addressed=addressed,
                mode=cfg.reply_mode,
                active=existing is not None,
                short_answer=existing.form.accepts_short_reply
                if existing and existing.form
                else None,
            )
            if turn is None:
                return _ACK
            trigger, question = turn
            cooldown = auto_cooldown(cfg.reply_mode, trigger)
            if not await asyncio.to_thread(self.store.claim, cfg, msg_id, cooldown):
                return _ACK
            # 结束指令必须在限流之前生效，包括正在推理、重启或等待问卷的情况。
            if trigger in ("end", "urgent"):
                self.consultations.end(key)
            capacity = _MAX_PENDING + (2 if trigger in ("end", "urgent") else 0)
            if len(self._pending) >= capacity or (
                cooldown
                and (trigger in self._auto or len(self._pending) >= _MAX_PENDING - 1)
            ):
                return _ACK
            session = None
            if trigger == "start":
                session = self.consultations.start(key)
            elif trigger in ("consult", "inquiry"):
                session = self.consultations.get(key)
                if session is None or session is not existing:
                    return _ACK
            request = _Turn(key, msg_id, trigger, question, session)
            # 不继承请求上下文，尤其是网页的 Trace 和任何用户身份。
            task = Context().run(asyncio.create_task, self._run(cfg, request))
            self._pending.add(task)
            task.add_done_callback(self._pending.discard)
            if session:
                session.jobs.add(task)
                task.add_done_callback(session.jobs.discard)
            if cooldown:
                self._auto[trigger] = task
                task.add_done_callback(lambda _: self._auto.pop(trigger, None))
        return _ACK

    async def _access_token(self, client: httpx.AsyncClient, cfg: QQSettings) -> str:
        async with self._token_lock:
            if (
                self._revision == cfg.revision
                and self._token
                and time.monotonic() < self._expires
            ):
                return self._token
            result = await client.post(
                "/app/getAppAccessToken",
                json={
                    "appId": cfg.app_id,
                    "clientSecret": cfg.app_secret,
                },
            )
            result.raise_for_status()
            data = result.json()
            token = data["access_token"]
            if not isinstance(token, str) or not token:
                raise ValueError
            self._expires = time.monotonic() + max(0, int(data["expires_in"]) - 60)
            self._revision, self._token = cfg.revision, token
            return token

    async def _run(self, cfg: QQSettings, turn: _Turn) -> None:
        session = turn.session
        try:
            if session is None:
                await asyncio.wait_for(self._respond(cfg, turn), timeout=90)
                return
            # 同一人只在一个图上逐轮恢复，其他成员不必等待。投递失败必须放弃
            # 已推进但用户没有收到的状态，不能拿下一条消息回答一份看不见的问卷。
            async with session.lock:
                if self.consultations.get(turn.key) is not session:
                    return
                delivered = False
                try:
                    delivered = await asyncio.wait_for(
                        self._respond(cfg, turn), timeout=150
                    )
                finally:
                    if not delivered or session.closed:
                        self.consultations.end(turn.key, session)
                    elif session.participating:
                        self.consultations.renew(turn.key, session)
        except Exception as exc:
            # 不记录响应体、URL、输入、群号或密钥。网络超时不重复投递。
            logger.warning("QQ 群被动回复未完成 ({})", type(exc).__name__)

    async def _answer(self, cfg: QQSettings, turn: _Turn) -> str:
        if turn.trigger == "end":
            return END_REPLY
        if turn.trigger == "start" and not turn.session:
            return "当前问诊人数较多，请稍后重新发送「417 开始问诊」。"
        if turn.session:
            try:
                return await asyncio.wait_for(
                    turn.session.answer(
                        turn.question,
                        start=turn.trigger == "start",
                        mention_only=cfg.reply_mode == "mention",
                        classify=turn.trigger == "inquiry",
                    ),
                    timeout=115,
                )
            except Exception as exc:
                turn.session.close()
                logger.warning("QQ 临时问诊未完成 ({})", type(exc).__name__)
                return ERROR_REPLY
        with logger.contextualize(qq_private=True):
            return await self._reply(turn.question)

    async def _respond(self, cfg: QQSettings, turn: _Turn) -> bool:
        group = cfg.group_openid
        if not cfg.allows(group) or await asyncio.to_thread(self.store.read) != cfg:
            return False
        if not turn.session:
            return await self._deliver(cfg, turn, await self._answer(cfg, turn), 1)
        # 仅慢问诊提示一次。进度和最终正文使用同一条被动消息的不同序号。
        job = asyncio.create_task(self._answer(cfg, turn))
        sequence = 1
        try:
            done, _ = await asyncio.wait({job}, timeout=_PROGRESS_AFTER)
            if not done and not job.done() and turn.session.status:
                if not await self._deliver(cfg, turn, turn.session.status, sequence):
                    return False
                sequence += 1
            return await self._deliver(cfg, turn, await job, sequence)
        finally:
            if not job.done():
                job.cancel()
            await asyncio.gather(job, return_exceptions=True)

    async def _deliver(
        self, cfg: QQSettings, turn: _Turn, answer: str, sequence: int
    ) -> bool:
        group = cfg.group_openid
        prefix = (
            f"【问诊 {turn.session.label}】"
            if turn.session and turn.session.participating
            else ""
        )
        if not answer.strip() or await asyncio.to_thread(self.store.read) != cfg:
            return False
        parts = reply_parts(answer, limit=760 - len(prefix))
        async with httpx.AsyncClient(
            transport=self._transport,
            base_url=_API,
            trust_env=False,
            follow_redirects=False,
            timeout=8,
        ) as client:
            token = await self._access_token(client, cfg)
            for seq, part in enumerate(parts, sequence):
                if await asyncio.to_thread(self.store.read) != cfg:
                    return False
                if (
                    turn.session
                    and self.consultations.get(turn.key) is not turn.session
                ):
                    return False
                result = await client.post(
                    f"/v2/groups/{group}/messages",
                    headers={
                        "Authorization": f"QQBot {token}",
                        "X-Union-Appid": cfg.app_id,
                    },
                    json={
                        "msg_type": 0,
                        "msg_id": turn.message_id,
                        "msg_seq": seq,
                        "content": prefix + part,
                    },
                )
                if result.status_code == 401 and self._token == token:
                    self._token = ""
                result.raise_for_status()
                # 即使回送事件缺少 author.bot，也不要把自己刚发的话再接一遍。
                if result.content:
                    receipt = result.json()
                    sent_id = receipt.get("id") if isinstance(receipt, dict) else None
                    if isinstance(sent_id, str) and 0 < len(sent_id) <= 512:
                        await asyncio.to_thread(self.store.claim, cfg, sent_id)
        return True
