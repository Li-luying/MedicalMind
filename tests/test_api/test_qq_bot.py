"""通过真实验签、隔离的 SQLite 和模拟 QQ HTTP 端点验证群消息边界。"""

import asyncio
import json
import secrets
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from nacl.signing import SigningKey

from mediZJ.api import auth
from mediZJ.api.main import app
from mediZJ.api.routers import qq_bot
from mediZJ.api.services import qq_group_reply as replies
from mediZJ.api.services.qq_bot_service import QQBotService, verify_callback
from mediZJ.api.services.qq_bot_store import QQBotStore, QQSettingsUpdate
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import login_payload

APP = "12345678"
GROUP = "test_group_123456"
CONFIG = "/api/qq-bot/config"
HOOK = "/api/qq-bot/webhook"
BIND = "/api/qq-bot/binding"
ACTION = {"x-medicalmind-action": "qq-bot"}
ACK = {"op": 12, "d": 0}


def edit(revision=0, **changes):
    return {"revision": revision, "app_id": APP, "enabled": False, **changes}


def event(message_id="test-message", group=GROUP, content=" <@!12345678> 测试问题"):
    return {
        "op": 0,
        "t": "GROUP_AT_MESSAGE_CREATE",
        "d": {
            "id": message_id,
            "group_openid": group,
            "author": {"member_openid": "test_member"},
            "content": content,
        },
    }


def signed(secret, msg, age=0):
    body = json.dumps(msg, ensure_ascii=False).encode()
    timestamp = str(int(time.time()) - age)
    key = SigningKey((secret.encode() * 32)[:32])
    return {
        "content": body,
        "headers": {
            "x-bot-appid": APP,
            "x-signature-timestamp": timestamp,
            "x-signature-ed25519": key.sign(timestamp.encode() + body).signature.hex(),
        },
    }


@pytest.fixture
def bot(tmp_path):
    return QQBotService(
        QQBotStore(tmp_path / "private"), AsyncMock(return_value="回答")
    )


@pytest.fixture
def client(tmp_path, monkeypatch, bot):
    SessionDB.reset()
    monkeypatch.setattr(
        auth, "_auth_service", auth.AuthService(SessionDB(str(tmp_path / "website.db")))
    )
    monkeypatch.setattr(qq_bot, "bot", bot)
    with TestClient(app, base_url="https://unit.test") as http:
        yield http
    SessionDB.reset()


def login(client, username="admin"):
    assert (
        client.post("/api/auth/login", json=login_payload(username)).status_code == 200
    )


def test_absent_credentials_and_admin_only(client, bot):
    assert client.post(HOOK, json=event()).status_code == 404
    assert client.get(HOOK).status_code == 401
    for code in (401, 403):
        assert client.get(CONFIG).status_code == code
        assert client.put(CONFIG, json=edit(), headers=ACTION).status_code == code
        assert client.delete(CONFIG + "?revision=0", headers=ACTION).status_code == code
        assert client.post(BIND + "?revision=0", headers=ACTION).status_code == code
        if code == 401:
            login(client, "bob")
    login(client)
    response = client.get(CONFIG)
    assert response.json() == {
        "revision": 0,
        "app_id": "",
        "enabled": False,
        "has_secret": False,
        "reply_mode": "mention",
        "group_openid": "",
        "candidate": "",
    }
    assert response.headers["cache-control"] == "no-store"
    assert client.put(CONFIG, json=edit()).status_code == 403
    assert (
        client.put(
            CONFIG, json=edit(), headers={**ACTION, "sec-fetch-site": "cross-site"}
        ).status_code
        == 403
    )
    assert (
        client.put(
            CONFIG, json=edit(), headers={**ACTION, "origin": "https://foreign.invalid"}
        ).status_code
        == 403
    )
    assert not bot.store.db.exists()


def test_config_round_trip_uses_private_storage_and_optimistic_lock(client, bot):
    login(client)
    key = secrets.token_hex(13)
    for fields in [
        {},
        {"app_secret": "bad"},
        {"app_secret": key, "enabled": True},
        {"app_secret": key, "url": "https://invalid.test"},
        {"app_secret": key, "enabled": "true"},
        {"app_secret": key, "reply_mode": "all"},
        {"app_secret": key, "group_openid": "*"},
        {"app_secret": key, "group_openid": "12345678"},
        {"app_secret": key, "group_openid": GROUP, "enabled": True},
    ]:
        res = client.put(CONFIG, json=edit(**fields), headers=ACTION)
        assert res.status_code == 422 and key not in res.text
        assert client.get(CONFIG).json()["revision"] == 0
    saved = client.put(CONFIG, json=edit(app_secret=key), headers=ACTION)
    assert saved.status_code == 200 and saved.json()["has_secret"] is True
    assert key not in saved.text and "app_secret" not in saved.text
    assert key not in repr(bot.store.read())
    assert bot.store.directory.stat().st_mode & 0o777 == 0o700
    for path in (bot.store.key, bot.store.db):
        assert path.stat().st_mode & 0o777 == 0o600
        assert key.encode() not in path.read_bytes()
    assert client.put(CONFIG, json=edit(), headers=ACTION).status_code == 409
    assert (
        client.put(CONFIG, json=edit(1, app_id="22222222"), headers=ACTION).status_code
        == 422
    )
    assert (
        client.put(CONFIG, json=edit(1, enabled=True), headers=ACTION).status_code
        == 422
    )
    assert client.put(
        CONFIG, json=edit(1, group_openid=GROUP, enabled=True), headers=ACTION
    ).json()["enabled"]
    assert client.post(BIND + "?revision=2", headers=ACTION).status_code == 422
    assert QQBotStore(bot.store.directory).read().app_secret == key
    assert client.delete(CONFIG + "?revision=1", headers=ACTION).status_code == 409
    status = client.delete(CONFIG + "?revision=2", headers=ACTION).json()
    assert (
        status["revision"] == 3 and not status["enabled"] and not status["has_secret"]
    )
    assert client.post(HOOK, **signed(key, event())).status_code == 404


def init(bot, enabled=False):
    secret = secrets.token_hex(11)
    bot.store.save(0, QQSettingsUpdate(**edit(app_secret=secret)))
    if enabled:
        bot.store.save(1, QQSettingsUpdate(**edit(1, group_openid=GROUP, enabled=True)))
    return secret


def test_real_challenge_and_event_signatures_with_no_web_cookie(client, bot):
    secret = init(bot)
    ts = str(int(time.time()))
    challenge = {"op": 13, "d": {"event_ts": ts, "plain_token": "test_token"}}
    headers = {"X-Bot-Appid": APP}
    response = client.post(HOOK, json=challenge, headers=headers)
    assert (
        response.status_code == 200 and response.json()["plain_token"] == "test_token"
    )
    pub = SigningKey((secret.encode() * 32)[:32]).verify_key
    pub.verify(
        (ts + "test_token").encode(), bytes.fromhex(response.json()["signature"])
    )
    for token in ("", '{"op":0}', "x" * 257):
        challenge["d"]["plain_token"] = token
        assert client.post(HOOK, json=challenge, headers=headers).status_code == 401
    assert client.post(HOOK, json=event(), headers=headers).status_code == 401
    assert client.post(HOOK, content=b"x" * 65537, headers=headers).status_code == 413
    assert client.post(HOOK, json=[], headers=headers).status_code == 400
    assert client.post(HOOK, json={"op": 13}, headers=headers).status_code == 400
    bad = signed(secret, event())
    bad["content"] += b" "
    assert client.post(HOOK, **bad).status_code == 401
    bad = signed(secret, event())
    bad["headers"]["x-bot-appid"] = "55555555"
    assert client.post(HOOK, **bad).status_code == 401
    for age in (-310, 310):
        assert client.post(HOOK, **signed(secret, event(), age)).status_code == 401
    assert client.post(HOOK, **signed(secret, event())).json() == ACK
    bot._reply.assert_not_awaited()


def test_binding_is_explicit_one_use_never_auto_enables(client, bot):
    secret = init(bot)
    login(client)

    def create():
        return client.post(BIND + "?revision=1", headers=ACTION).json()["command"]

    first, second = create(), create()

    def bind(command, group=GROUP):
        assert (
            client.post(
                HOOK, **signed(secret, event(content=command, group=group))
            ).json()
            == ACK
        )
        status = client.get(CONFIG).json()
        assert not status["enabled"] and status["group_openid"] == ""
        return status["candidate"]

    assert not bind(first)
    assert not bind("hello")
    assert bind("<@12345678> " + second) == GROUP
    assert bind(second, "some_other_group") == GROUP
    bot._reply.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_signed_at_in_approved_group_one_passive_reply_per_id(bot):
    secret = init(bot, True)
    cfg = bot.store.read()
    calls = []

    def transport(request):
        calls.append(request)
        if request.url.path == "/app/getAppAccessToken":
            assert json.loads(request.content) == {"appId": APP, "clientSecret": secret}
            return httpx.Response(
                200, json={"access_token": "dummy", "expires_in": "7200"}
            )
        assert (
            request.url.host == "api.bot.qq.com"
            and request.url.path == f"/v2/groups/{GROUP}/messages"
        )
        assert request.headers["authorization"] == "QQBot dummy"
        assert request.headers["x-union-appid"] == APP
        return httpx.Response(200, json={"id": "ok"})

    bot._transport = httpx.MockTransport(transport)

    async def send(msg):
        req = signed(secret, msg)
        checked = verify_callback(cfg, req["headers"], req["content"])
        assert await bot.receive(cfg, checked) == ACK

    for wrong in (
        "C2C_MESSAGE_CREATE",
        "AT_MESSAGE_CREATE",
        "GROUP_MESSAGE_CREATE",
        "MESSAGE_CREATE",
    ):
        await send({**event(), "t": wrong})
    for ignored in (
        event(group="foreign_group"),
        event(content=" "),
        event(content="A" * 1201),
        event(content="/绑定 abc"),
        {"op": 0, "t": "GROUP_AT_MESSAGE_CREATE", "d": None},
    ):
        await send(ignored)
    for invalid in (
        {"author": {}},
        {"attachments": [{}]},
        {"group_openid": "../untrusted"},
        {"id": ""},
    ):
        msg = event()
        msg["d"].update(invalid)
        await send(msg)
    assert not bot._pending and not calls
    await asyncio.gather(*(send(event()) for _ in range(5)))
    await asyncio.gather(*bot._pending)
    await send(event())
    await send(event("new-id"))
    await asyncio.gather(*bot._pending)
    assert bot._reply.await_count == 2
    bot._reply.assert_called_with("测试问题")
    assert len(calls) == 3
    for req, msg_id in zip(calls[1:], ("test-message", "new-id")):
        assert json.loads(req.content) == {
            "msg_type": 0,
            "msg_id": msg_id,
            "msg_seq": 1,
            "content": "回答",
        }
    assert not QQBotStore(bot.store.directory).claim(cfg, "new-id")
    assert "测试问题".encode() not in bot.store.db.read_bytes()
    await bot.stop()


@pytest.mark.asyncio
async def test_disabled_during_inference_and_shutdown_cancel(bot):
    init(bot, True)
    cfg = bot.store.read()
    start, release = asyncio.Event(), asyncio.Event()

    async def pause(_text):
        start.set()
        await release.wait()
        return "迟到的回复"

    bot._reply = pause
    token = AsyncMock()
    bot._access_token = token
    assert await bot.receive(cfg, event()) == ACK
    await asyncio.wait_for(start.wait(), 2)
    bot.store.save(2, QQSettingsUpdate(**edit(2, group_openid=GROUP)))
    release.set()
    await asyncio.gather(*bot._pending)
    token.assert_not_awaited()
    assert await bot.receive(cfg, event("late")) == ACK and not bot._pending
    start.clear()
    release.clear()
    bot.store.save(3, QQSettingsUpdate(**edit(3, group_openid=GROUP, enabled=True)))
    for i in range(5):
        await bot.receive(bot.store.read(), event(str(i)))
    await asyncio.wait_for(start.wait(), 2)
    assert len(bot._pending) == 3
    await bot.stop()
    assert not bot._pending


@pytest.mark.asyncio
async def test_send_failure_does_not_retry_or_forward_credentials(bot):
    init(bot, True)
    cfg = bot.store.read()
    requests = []

    def responder(req):
        requests.append(req.url.path)
        if len(requests) == 1:
            return httpx.Response(
                200, json={"access_token": "dummy", "expires_in": 100}
            )
        if len(requests) == 2:
            return httpx.Response(401)
        return httpx.Response(302, headers={"Location": "https://foreign.invalid/"})

    bot._transport = httpx.MockTransport(responder)
    for msg_id in ("msg1", "msg1", "msg2"):
        await bot.receive(cfg, event(msg_id))
        await asyncio.gather(*bot._pending)
    assert requests == [
        "/app/getAppAccessToken",
        f"/v2/groups/{GROUP}/messages",
        "/app/getAppAccessToken",
    ]
    assert not bot._token


@pytest.mark.asyncio
async def test_group_reuses_routing_without_private_context(monkeypatch):
    llm = SimpleNamespace(chat=AsyncMock(return_value="<!--final-->408"))
    constructor = Mock(return_value=llm)
    search = Mock(return_value=[SimpleNamespace(content="知识片段")])
    monkeypatch.setattr(replies, "LLMClient", constructor)
    monkeypatch.setattr(replies, "search_knowledge", search)
    assert "急诊" in await replies.group_reply("我呼吸困难")
    assert "隐私" in await replies.group_reply("邮箱 example@example.test")
    constructor.assert_not_called()
    assert await replies.group_reply("24 乘 17") == "408"
    assert len(llm.chat.await_args.args[0]) == 2
    assert "417 健康管家" in llm.chat.await_args.args[0][0]["content"]
    search.assert_not_called()
    llm.chat.return_value = "可以注意调整作息。"
    response = await replies.group_reply("怎样改善睡眠质量")
    assert "健康科普" in response and "调整作息" in response
    assert "知识片段" in llm.chat.await_args.args[0][0]["content"]
    search.side_effect = replies.KnowledgeUnavailableError()
    llm.chat.return_value = "<think>内部</think>"
    assert "内部" not in await replies.group_reply("我发烧了")
    llm.chat.return_value = "x" * 510
    assert "复杂" in await replies.group_reply("我发烧了")
    llm.chat.return_value = "你好"
    assert await replies.group_reply("你好") == "你好"


def normal(text, message_id="normal-1", **fields):
    msg = event(message_id, content=text)
    msg["t"] = "GROUP_MESSAGE_CREATE"
    msg["d"].update(fields)
    return msg


def set_mode(bot, mode="lively", enabled=True):
    revision = bot.store.read().revision
    update = QQSettingsUpdate(
        **edit(revision, group_openid=GROUP, enabled=enabled, reply_mode=mode)
    )
    bot.store.save(revision, update)
    return bot.store.read()


def test_old_encrypted_config_keeps_mention_only_and_mode_roundtrips(client, bot):
    import sqlite3
    from contextlib import closing

    secret = init(bot)
    old = json.dumps(
        {"app_id": APP, "app_secret": secret, "group_openid": "", "enabled": False}
    )
    with closing(sqlite3.connect(bot.store.db)) as db, db:
        db.execute(
            "UPDATE config SET payload=?",
            (bytes(bot.store._box().encrypt(old.encode())),),
        )
    login(client)
    status = client.get(CONFIG).json()
    assert status["reply_mode"] == "mention" and not status["enabled"]
    for revision, mode in enumerate(["lively", "natural", "mention"], start=1):
        response = client.put(
            CONFIG, json=edit(revision, reply_mode=mode), headers=ACTION
        )
        assert response.status_code == 200 and response.json()["reply_mode"] == mode
        assert secret not in response.text
        cfg = QQBotStore(bot.store.directory).read()
        assert cfg.reply_mode == mode and not cfg.enabled and cfg.app_secret == secret


def test_ordinary_group_messages_never_bind_or_enable(client, bot):
    secret = init(bot)
    set_mode(bot, enabled=False)
    login(client)
    command = client.post(BIND + "?revision=2", headers=ACTION).json()["command"]
    for text in ("早安", "417 在吗", "怎么改善睡眠", command, f"<@!{APP}> {command}"):
        assert client.post(HOOK, **signed(secret, normal(text))).json() == ACK
    assert not bot.store.status()["candidate"] and not bot.store.status()["enabled"]
    bot._reply.assert_not_awaited()


def fake_qq(bot):
    posted = []

    def transport(req):
        if req.url.path == "/app/getAppAccessToken":
            return httpx.Response(
                200, json={"access_token": "dummy", "expires_in": 7200}
            )
        assert req.url.path == f"/v2/groups/{GROUP}/messages"
        payload = json.loads(req.content)
        assert payload["msg_seq"] == 1 and payload["msg_type"] == 0
        posted.append(payload["msg_id"])
        return httpx.Response(200, json={"id": f"robot-receipt-{len(posted)}"})

    bot._transport = httpx.MockTransport(transport)
    return posted


async def deliver(bot, cfg, msg):
    signed_event = signed(cfg.app_secret, msg)
    verified = verify_callback(cfg, signed_event["headers"], signed_event["content"])
    assert await bot.receive(cfg, verified) == ACK
    await asyncio.gather(*bot._pending)


@pytest.mark.asyncio
async def test_auto_messages_filter_before_inference_and_ignore_echoes(bot):
    init(bot)
    cfg = set_mode(bot)
    posted = fake_qq(bot)
    for skipped in (
        normal("大家早上好", group_openid="different_group"),
        normal("今天下雨了", author={"member_openid": "another_bot", "bot": True}),
        normal("我头疼怎么办", author={"member_openid": APP}),
        normal("今天怎么样", mentions=[{"member_openid": "other_member"}]),
        normal("中午吃啥？", mentions=[{"scope": "all"}]),
        normal("今晚加班吗", mentions=[None]),
        normal("<@!999999999> 你还好吗"),
        normal("今天下班了", attachments=[{"url": "https://example.test"}]),
        normal("请联系我：13800000000 我头疼"),
        normal("我的邮箱是 user@example.test，今天心情怎么样"),
        normal("今天加班，别回我了"),
        normal("https://example.test/ 今天怎么样"),
        normal("/绑定 000000000000"),
        normal("收到"),
        normal("哈哈哈哈哈哈"),
        normal("好" * 361 + "吗"),
        normal(""),
    ):
        await deliver(bot, cfg, skipped)
    assert posted == []
    bot._reply.assert_not_awaited()

    turn = normal("终于下班啦！", "member-1")
    await asyncio.gather(*(bot.receive(cfg, turn) for _ in range(5)))
    await asyncio.gather(*bot._pending)
    await deliver(bot, cfg, event("member-1", content="同一消息以另一个事件推送"))
    await deliver(bot, cfg, normal("417 在吗", "robot-receipt-1"))
    assert posted == ["member-1"]
    bot._reply.assert_called_once_with("终于下班啦!")
    for text in ("终于下班啦", "test_member", "member-1", "robot-receipt-1"):
        assert text.encode() not in bot.store.db.read_bytes()


@pytest.mark.asyncio
async def test_active_mode_separate_cooldowns_do_not_block_urgent_or_named_turns(
    bot, monkeypatch
):
    init(bot)
    cfg = set_mode(bot)
    posted = fake_qq(bot)
    clock = [time.time()]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    await deliver(bot, cfg, normal("今天大家好啊", "hello"))
    await deliver(bot, cfg, normal("下班了好开心", "too-soon"))
    await deliver(bot, cfg, normal("最近我总是头疼", "health"))
    await deliver(bot, cfg, normal("睡不好怎么办", "second-health"))
    await deliver(bot, cfg, normal("我现在呼吸困难", "urgent"))
    await deliver(bot, cfg, normal("417，讲个笑话吧", "named"))
    await deliver(bot, cfg, event("at"))
    await deliver(bot, cfg, normal("在吗", "qq-at", mentions=[{"is_you": True}]))
    await deliver(bot, cfg, normal(f"<@!{APP}> 在吗", "qq-inline"))
    assert posted == ["hello", "health", "urgent", "named", "at", "qq-at", "qq-inline"]
    assert bot._reply.await_args_list[3].args == ("讲个笑话吧",)
    clock[0] += 8
    await deliver(bot, cfg, normal("又睡不着了", "next-health"))
    await deliver(bot, cfg, normal("我刚刚下课", "chat-throttled"))
    assert posted[-1] == "next-health"
    clock[0] += 12
    await deliver(bot, cfg, normal("下班了好开心", "too-soon"))
    await deliver(bot, cfg, normal("今天终于放假啦", "next-chat"))
    assert posted[-2:] == ["next-health", "next-chat"]


@pytest.mark.asyncio
async def test_lively_mode_fairness_and_shutdown(bot):
    init(bot)
    cfg = set_mode(bot)
    posted = fake_qq(bot)
    hold = asyncio.Event()

    async def delay(_question):
        await hold.wait()
        return "回答"

    bot._reply = delay
    await asyncio.gather(
        *(bot.receive(cfg, normal("今天天气不错", f"chat-{i}")) for i in range(8))
    )
    assert len(bot._pending) == len(bot._auto) == 1
    await bot.receive(cfg, normal("我头疼了", "health"))
    await bot.receive(cfg, event("direct"))
    assert len(bot._auto) == 2 and len(bot._pending) == 3
    await bot.stop()
    assert not bot._auto and not bot._pending and not posted


@pytest.mark.asyncio
async def test_shared_group_cooldown_is_atomic_across_workers(bot):
    init(bot)
    cfg = set_mode(bot, mode="natural")
    other = QQBotService(QQBotStore(bot.store.directory), bot._reply)
    posted = fake_qq(bot)
    other_posted = fake_qq(other)
    await asyncio.gather(
        deliver(bot, cfg, normal("大家早上好", "hi")),
        deliver(other, cfg, normal("晚饭吃什么？", "dinner")),
    )
    assert len(posted + other_posted) == bot._reply.await_count == 1
    cfg = set_mode(bot, mode="mention")
    await deliver(bot, cfg, normal("417 你在吗", "named"))
    await deliver(bot, cfg, normal("心情不好怎么办", "mood"))
    assert bot._reply.await_count == 1
    await deliver(bot, cfg, event("direct"))
    assert bot._reply.await_count == 2


@pytest.mark.asyncio
async def test_friend_prompt_routes_chatter_without_knowledge_or_personal_data(
    monkeypatch,
):
    llm = SimpleNamespace(
        chat=AsyncMock(return_value="<!--final-->下班快乐！今晚打算怎么犒劳自己？")
    )
    monkeypatch.setattr(replies, "LLMClient", lambda: llm)
    monkeypatch.setattr(
        replies, "search_knowledge", Mock(side_effect=AssertionError("闲聊不检索"))
    )
    assert "隐私" in await replies.group_reply("验证码是 678912")
    assert "紧急情况" in await replies.group_reply("突然胸痛，电话是 13800000000")
    assert not llm.chat.called
    assert "下班快乐" in await replies.group_reply("我终于下班了")
    llm.chat.assert_awaited_once()
    messages = llm.chat.await_args.args[0]
    assert len(messages) == 2 and messages[1] == {
        "role": "user",
        "content": "我终于下班了",
    }
    prompt = messages[0]["content"]
    assert all(
        tag in prompt for tag in ("417 健康管家", "MedicalMind", "活泼", "全群可见")
    )
    llm.chat.return_value = "<@!12345678> 快来"
    assert "不适合公开" in await replies.group_reply("你好")


@pytest.mark.asyncio
async def test_chat_affirmations_are_not_diagnoses_but_medical_advice_remains_checked(
    monkeypatch,
):
    llm = SimpleNamespace(chat=AsyncMock())
    monkeypatch.setattr(replies, "LLMClient", lambda: llm)
    monkeypatch.setattr(replies, "search_knowledge", Mock(return_value=[]))
    friendly = "准备面试就是很累，给自己一点时间吧。"
    llm.chat.return_value = "<!--final-->" + friendly
    assert await replies.group_reply("我面试没过，好难过") == friendly
    llm.chat.return_value = "您患有某种疾病。"
    assert "需要医生" in await replies.group_reply("我发烧了")
    assert "需要医生" in await replies.group_reply("你好")
    llm.chat.return_value = "建议服用某药20mg。"
    assert "需要医生" in await replies.group_reply("你好")
    llm.chat.return_value = "示" * 510
    assert (await replies.group_reply("你好")).endswith("…")
