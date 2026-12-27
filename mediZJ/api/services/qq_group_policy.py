"""在本站决定是否接话。只检查当前纯文本，不请求模型、不读取或存储个人记忆。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from typing import Literal

from mediZJ.api.services.qq_bot_store import ReplyMode
from mediZJ.api.services.safety_service import SafetyDecision, SafetyGate, SafetyInput
from mediZJ.api.services.triage_rules import find_red_flags
from mediZJ.swarm.intent_classifier import try_rule_classify

Trigger = Literal[
    "direct", "urgent", "health", "chat", "start", "consult", "inquiry", "end"
]

# 联系方式、口令、病历标识等不适合发送给模型。仅做常见模式拦截，不能保证识别所有隐私。
_PRIVATE = re.compile(
    r"(?<!\d)(?:1[3-9](?:[ -]?\d){9}|\d{17}[0-9Xx]|\d{15,19})(?!\d)|"
    r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|"
    r"(?:身份证|住院号|就诊号|病历号|医保号|银行卡号|验证码|取件码|密码|密钥|微信号|家庭住址|收货地址)"
    r"\s*(?:是|为|[:：]|\d)|(?:appsecret|api[_ -]?key|access[_ -]?token)\s*[:=]|"
    r"(?:sk-|m0-)[a-zA-Z0-9_-]{10,}",
    re.I,
)
_CALL = re.compile(
    r"^(?:喂[，, ]*|嗨[，, ]*|请问[，, ]*)?(?:小?417(?:号|[ ]*健康管家|[ ]*管家)?(?!\d)|"
    r"四一七|小管家|健康管家|medicalmind)(?:[，,！!。:：？?~～\s]*)(.*)$",
    re.I | re.S,
)
_QUIET = re.compile(
    r"(?:不要|别|不用|无需|不必)(?:再)?(?:回(?:答|复|我)?|接话|搭话|插话|发言)|请勿回复"
)
_NOISE = re.compile(
    r"(?:嗯+|哦+|啊+|哈+|呵+|嘿+|[好行]的?[呀吧哒啊]?|收到|知道了|明白了|可以|确实|对的?|"
    r"\+1|[6８8]+|[1-9]\d*|ok(?:ay)?|[?？!！。~～.…]+|笑死|[a-z]{0,2})[.!！。~～…]*",
    re.I,
)
_HEALTH = re.compile(
    r"健康|睡眠|熬夜|早醒|睡不好|睡不醒|不舒服|不适合吃|生病|发冷|发炎|低烧|高烧|嗓子|"
    r"鼻塞|流鼻涕|拉肚子|反酸|便秘|心慌|心悸|气短|喘不过气|皮肤痒|关节|体温|体检|"
    r"看病|医院|医生|急诊|处方|消炎药|感冒药|退烧药|疫苗|血氧|减肥|减脂|营养|补钙|饮食|"
    r"运动后|健身|怎么锻炼|抑郁|焦虑症|心理咨询|偏头痛|失去食欲|月经|经期|备孕|孕期"
)
_SOCIAL = re.compile(
    r"[？?]|请问|有谁|有人(?:在|想|知道|会|能|要)|大伙|各位|大家|谁知道|求推荐|求助|怎么办|"
    r"怎么|如何|为什么|为啥|啥意思|哪里|哪个|什么|要不要|有没有|好不好|多少|吗[呀啊呢嘛~～。!！]*$|"
    r"好累|累死|累了|好烦|烦死|难过|伤心|开心|高兴|好耶|快乐|紧张|心情|压力|孤独|寂寞|"
    r"失落|无聊|崩溃|焦虑|委屈|沮丧|失恋|好怕|害怕|好笑|想哭|撑不住|不开心|陪我|聊聊|"
    r"早上好|早安|晚安|晚上好|哈喽|大家好|新年好|生日快乐|早呀|早哇|^早$|^晚好"
)
# 活泼模式还会接住日常小事、玩笑和趣闻，不对无意义的单字、转发或连续刷屏逐条响应。
_SMALL_TALK = re.compile(
    r"今天|昨天|明天|周末|放假|刚刚|终于|居然|竟然|下班|上班|下课|考试|毕业|上岸|录取|"
    r"加班|摸鱼|开黑|打游戏|电影|追剧|奶茶|火锅|外卖|好吃|饿了|吃饭|旅游|出门|下雨|下雪|"
    r"太棒|绝了|离谱|救命啊|绷不住|笑死我|好家伙|太难了|破防|好消息|猜猜|最喜欢|我想|我刚|"
    r"哈哈.+|.+哈哈|[😂🤣🥳😭🥹😆]"
)


def contains_private(text: str) -> bool:
    return bool(_PRIVATE.search(unicodedata.normalize("NFKC", text)))


def emergency(text: str) -> bool:
    return bool(find_red_flags([text])) or (
        SafetyGate().evaluate(SafetyInput(user_text=text)).decision
        == SafetyDecision.EMERGENCY_STOP
    )


def choose_turn(
    text: str, *, addressed: bool, mode: ReplyMode
) -> tuple[Trigger, str] | None:
    """返回接话原因和本条正文。未点名的消息只在明确开放的两种模式下参与。"""
    if not text or len(text) > 1200 or text.startswith("/绑定"):
        return None
    if addressed:
        return "direct", text
    if mode not in ("natural", "lively"):
        return None
    normalized = unicodedata.normalize("NFKC", text).strip()
    if normalized.startswith(
        ("/", "!", "【转发", "[分享", "[聊天记录")
    ) or _QUIET.search(normalized):
        return None
    if re.search(r"https?://|www\.|<@|@\S|\[CQ:|<qqbot-", normalized, re.I):
        return None
    if emergency(normalized):
        return "urgent", normalized
    if contains_private(normalized):
        return None
    call = _CALL.fullmatch(normalized)
    if call:
        return "direct", call[1].strip() or "在吗"
    if len(normalized) > 360 or _NOISE.fullmatch(normalized):
        return None
    route = try_rule_classify(normalized)
    if route and not route.skip_long_term:
        return "health", normalized
    if _HEALTH.search(normalized):
        return "health", normalized
    if route or _SOCIAL.search(normalized):
        return "chat", normalized
    if mode == "lively" and _SMALL_TALK.search(normalized):
        return "chat", normalized
    return None


def auto_cooldown(mode: ReplyMode, trigger: Trigger) -> tuple[str, int] | None:
    if trigger == "chat":
        return "chat", 20 if mode == "lively" else 90
    if trigger == "health":
        return "health", 8 if mode == "lively" else 15
    return None


_BEGIN = re.compile(
    r"^/?(?:开始|开启|重新|重开|重新开始)(?:临时)?问诊(?:吧)?(?:[\s:，,。！!]+(.*))?$",
    re.S,
)
_END = re.compile(r"^/?(?:结束|取消|退出|停止|关闭)(?:临时)?问诊(?:吧)?[。！!]*$")
_FOLLOWUP = re.compile(
    r"^(?:没[吃用去]|还[疼痛]|今天开始|昨天开始|刚开始|那[么还要吃我怎该需有可会能呢]|"
    r"这种情况|这样[的呢需]|要多久|多久能|需要[做去]|重复问题|查看问卷|重发问卷|"
    r"(?:大概|约|差不多|已经)?[零一二两三四五六七八九十百半几数\d.]+\s*(?:度|天|周|个?月|分钟|小时|次|岁|年|分|℃))"
    r"|(?:酸痛|痛|疼|痒|难受|恶心|头晕|发热|咳|用药|吃药|不舒服|断断续续|更严重|没好转|好转了|加重了)"
)
_ANSWER = re.compile(
    r"^(?:没|否|无|有|不知道|不清楚|不确定|偶尔|经常|正常|轻微|男|女|左边|右边|中间|两边|是的?|不是|对|没有.{0,14}|没了|没有过|"
    r"\d{1,3}(?:\.\d{1,2})?(?:/\d{1,3})?)[。！!]*$"
)


def choose_member_turn(
    text: str,
    *,
    addressed: bool,
    mode: ReplyMode,
    active: bool,
    short_answer: Callable[[str], bool] | None = None,
) -> tuple[Trigger, str] | None:
    """先识别本人明确的会话指令。临时问诊期间不将随便一句群聊当作问卷答案。"""
    if not text or len(text) > 1200 or (not addressed and mode == "mention"):
        return None
    normalized = unicodedata.normalize("NFKC", text).strip()
    call = _CALL.fullmatch(normalized)
    body = call[1].strip() if call else normalized
    directed = addressed or bool(call)
    if _END.fullmatch(body):
        return "end", ""
    if _QUIET.search(normalized) or normalized.startswith(
        ("【转发", "[分享", "[聊天记录")
    ):
        return None
    if emergency(body):
        return "urgent", body
    if re.search(r"https?://|www\.|<@|@\S|\[CQ:|<qqbot-", normalized, re.I):
        return None
    if contains_private(normalized):
        return ("direct", body) if directed else None
    begin = _BEGIN.fullmatch(body)
    if begin:
        return "start", (begin[1] or "").strip()
    turn = choose_turn(text, addressed=addressed, mode=mode)
    if not active or not body or body.startswith(("/", "!")):
        return turn
    if _AMBIGUOUS_CHAT.search(body) and not (turn and turn[0] == "health"):
        return turn
    if short_answer and (short_answer(body) or _ANSWER.fullmatch(body)):
        return "consult", body
    if turn and turn[0] == "health":
        return "consult", body
    rule = try_rule_classify(body)
    if rule and rule.skip_long_term:
        return turn
    if _FOLLOWUP.search(body) or (directed and (rule or _HEALTH.search(body))):
        return "consult", body
    if directed:
        # 明确向机器人提问、不确定是否与本次问诊有关时，先只用当前消息分流。
        return ("consult" if short_answer else "inquiry"), body
    return turn


_AMBIGUOUS_CHAT = re.compile(
    r"代码|编程|写诗|写首|笑话|唱歌|猜谜|天气|足球|篮球|开黑|打游戏|电影|你是谁|Python|吃饭吗|上班|下班|开会|周末|上课|放假|考试|上岸|毕业|早上好|晚上好",
    re.I,
)
