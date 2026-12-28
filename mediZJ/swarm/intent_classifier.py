"""区分健康咨询与通用请求，直接生成非医疗回复。"""

import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from mediZJ.core.llm_client import LLMClient
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.core.stream_token_router import FINAL_MARKER, StreamTokenRouter, strip_final_marker

# 合法意图取值
_MEDICAL = "medical"
_OTHERS = "others"
_VALID_INTENTS = frozenset({_MEDICAL, _OTHERS})
_MEDICAL_MARKER = "[[MEDICAL]]"
_EDUCATION_MARKER = "[[EDUCATION]]"
# “检查代码”“医院管理系统开发”等不是靠字面医疗名词就能判定的诉求。
_AMBIGUOUS = re.compile(
    r"代码|编程|编译|脚本|程序|软件|算法|数据库|系统设计|管理系统|后台开发|网页|界面|"
    r"作文|文案|造句|翻译|写诗|写作|润色|小说|电影|痛点|痛快|心疼|痛苦|维修|排查|语法|bug|python|javascript|sql",
    re.IGNORECASE,
)

# 医疗关键词优先。只有整句话都是独立社交用语才可以直接闲聊。
# 不能用 startswith("你好")，否则“你好，我这两天不舒服”可能丢失医疗诉求。
_MEDICAL_KEYWORDS = frozenset({
    "疼", "痛", "发烧", "发热", "咳嗽", "咳痰", "头晕", "恶心", "呕吐", "腹泻",
    "血压", "血糖", "血脂", "心率", "过敏", "皮疹", "失眠", "水肿",
    "用药", "服药", "吃药", "剂量", "副作用", "忌口", "疗程",
    "症状", "病史", "检查报告", "化验", "复查", "就医", "挂号", "手术",
    "确诊", "治疗", "康复",
    "睡不着", "布洛芬", "感冒", "糖尿病", "咽喉",
})

# 规则结果的置信度：刻意低于 clarify 短路门限（0.95），
# 避免用置信度数值隐式控制"是否跳过澄清"。
_RULE_CONFIDENCE = 0.9

# 只接受完整、独立的通用科普问句。任何个人情况、用量、伴随症状或
# 第二个问题都会使 fullmatch 失败，仍由原来的澄清及分解流程判断。
_TOPICS = r"(?:高血压|糖尿病|高血脂|冠心病|骨质疏松|脂肪肝|高尿酸血症|贫血|近视|龋齿|流感)"
_HOW = r"(?:应该|需要|可以)?(?:如何|怎样|怎么)"
_DAILY = r"(?:(?:健康)?(?:成年人|成人))?(?:每天|每日|一天)?(?:通常|一般)?(?:应该|需要|要)?"
_METRIC = r"(?:血压|空腹血糖|静息心率|体温|血脂|血氧饱和度|体重指数)"
_EDUCATION_PATTERNS = {
    "sleep": (
        rf"(?:{_HOW}(?:才能|能)?(?:改善|提高|提升)睡眠质量|"
        rf"睡眠质量{_HOW}(?:提高|改善|提升)|(?:改善|提高|提升)睡眠质量(?:有(?:什么|哪些)(?:方法|办法|建议)|的方法)|"
        rf"{_HOW}(?:才能|能)?睡得更好|"
        rf"{_DAILY}睡(?:几个小时|多少个?小时|多久)(?:比较好|才够|合适|最好)?)"
    ),
    "activity": (
        rf"(?:{_DAILY}(?:运动|锻炼)(?:多长时间|多久)|{_DAILY}走多少步)"
        r"(?:比较好|合适|最好)?"
    ),
    "hydration": (
        rf"(?:(?:运动|锻炼|跑步)(?:前|后|时){_HOW}(?:补充水分|补水|喝水)|"
        rf"{_DAILY}喝(?:多少|几杯)水(?:比较好|合适|最好)?)"
    ),
    "range": (
        rf"(?:成年人|成人)?(?:{_METRIC}的?正常(?:值|范围)|正常{_METRIC}(?:值|范围)?)"
        r"(?:是多少|是什么|是多少到多少)?"
    ),
    "diet": (
        rf"{_TOPICS}(?:患者|人群)?(?:的|平时|日常)?(?:饮食(?:上|方面)?"
        r"(?:有哪些注意事项|注意事项|建议|(?:要|应该|需要)?注意(?:什么|哪些方面))|"
        r"(?:适合|应该|可以)吃什么(?:食物)?|(?:该|应该)?怎么吃(?:比较好)?)"
    ),
    "medication": r"(?:服用|使用)?(?:布洛芬|对乙酰氨基酚)(?:的|有哪些|有什么)?注意事项",
    "definition": rf"(?:什么是{_TOPICS}|{_TOPICS}(?:是什么|是什么意思|的定义)|(?:介绍|科普)一下{_TOPICS})",
    "prevention": rf"(?:{_HOW}预防{_TOPICS}|{_TOPICS}{_HOW}预防)",
}

EDUCATION_TOPICS = frozenset(_EDUCATION_PATTERNS)


QUICK_TOPICS = frozenset({"sleep", "activity", "hydration", "diet", "prevention", "definition"})
_BRIEF_PREFIX = re.compile(
    r"^请?(?:用?一句话(?:告诉我|说明|解释|回答|说说)?|(?:简短|简要|简单)(?:地)?(?:说说|说一下|回答|解释|告诉我))[，,：: ]*"
)
_BRIEF_SUFFIX = re.compile(r"[，,。？? ]+请?(?:用?一句话回答|简短回答|简短点|简洁点|说重点|别长篇大论)$")


def education_topic(question: str) -> str | None:
    """返回经过白名单校验的主题标识，绝不把输入内容当作主题。"""
    text = question.strip()
    if len(text) > 56:
        return None
    # 只归一化完整礼貌前缀、语气词和无歧义同义表达，绝不裁掉第二个问题或个人信息。
    text = re.sub(r"^(?:你好|您好)[，, ]+", "", text)
    text = re.sub(r"^(?:请问一下|想了解一下|请问|请教一下)[，, ]*", "", text)
    text = text.rstrip("？?。").removesuffix("呢")
    # 只忽略首尾的篇幅要求，仍须整句匹配。后续检索和作答继续使用原问题。
    core = _BRIEF_SUFFIX.sub("", _BRIEF_PREFIX.sub("", text)).rstrip("？?。")
    for topic, rule in _EDUCATION_PATTERNS.items():
        if re.fullmatch(rule, core if topic in QUICK_TOPICS else text):
            return topic
    return None


_SOCIAL = re.compile(
    r"(?:你好|您好|哈喽|哈啰|嗨|在吗|在不在|早安|午安|晚安|早上好|上午好|下午好|中午好|晚上好|"
    r"谢谢(?:你|您|啦|了)?|多谢|非常感谢|感谢(?:你|您)?|辛苦了|不客气|再见|拜拜|回头见|"
    r"你是谁|你能做什么|你有什么功能|介绍一下你自己|聊聊天|陪我聊聊天|我们聊聊天|"
    r"hi|hello|hey|thanks|thank you|bye|goodbye|good morning|good evening)"
    r"[呀啊呢哦啦嘛吗]?[😊🙂👋🙏]*",
    re.IGNORECASE,
)


def is_plain_chat(question: str) -> bool:
    """仅匹配完整的寒暄、致谢、告别与能力询问；组合句中的每个分句都要匹配。"""
    text = (question or "").strip().strip("，,。.!！?？~～")
    if not text or len(text) > 48:
        return False
    parts = re.split(r"[，,。.!！?？~～]+", text)
    return all(_SOCIAL.fullmatch(part.strip()) is not None for part in parts)


# 有些网关会严格服从“只回答数字”，连系统要求的正文标记也省略。
# 只接受完整的纯算式和纯数字。斜杠、连字符可能是血压或范围，不作除法、减法处理。
_NUMBER = r"[0-9]{1,10}(?:\.[0-9]{1,10})?"
_OP = r"(?:加上?|减去?|乘以?|除以?|[+×*÷])"
_SUFFIX = r"(?:等于多少|是多少|等于几|等于|=)?[？?，,。]?(?:只(?:回答|输出|给出|返回)(?:数字|结果|答案))?[。.!！]?"
_EXPRESSION = re.compile(rf"(?:请(?:问)?|帮我)?(?:计算|算一下)?{_NUMBER}{_OP}{_NUMBER}{_SUFFIX}")
_CONTINUE = re.compile(rf"(?:把|将|用)?(?:上(?:一?[次步]|一个)的?结果|刚才的?结果)?再{_OP}{_NUMBER}{_SUFFIX}")
_ANSWER_NUMBER = re.compile(rf"-?{_NUMBER}")


def _plain_calculation(question: str, history: list[dict[str, str]], reply: str) -> bool:
    """仅在可见历史是由独立算式开始的连续算术对话时接受无标记的数字。"""
    if not _ANSWER_NUMBER.fullmatch(reply) or len(history) % 2 or len(question) > 120:
        return False

    def is_expression(text: str, followup: bool) -> bool:
        compact = "".join(text.split())
        return bool(_EXPRESSION.fullmatch(compact) or (followup and _CONTINUE.fullmatch(compact)))

    if not is_expression(question, bool(history)):
        return False
    for index in range(0, len(history), 2):
        previous, answer = history[index:index + 2]
        if (
            previous["role"] != "user"
            or answer["role"] != "assistant"
            or len(previous["content"]) > 120
            or not is_expression(previous["content"], index > 0)
            or not _ANSWER_NUMBER.fullmatch(answer["content"].strip())
        ):
            return False
    return True


@dataclass
class IntentResult:
    """意图识别结果。"""

    intent: str            # medical | others
    confidence: float      # 0.0 ~ 1.0
    source: str            # "rule" | "llm" | "fallback"
    reason: str = ""
    reply: str = ""  # 联合分流调用返回的非医疗答案
    general_education: bool = False  # 联合分流已确认的单项日常科普，仍须在主图核验

    @property
    def skip_long_term(self) -> bool:
        """是否跳过 Mem0 长期记忆检索（仅非医疗输入跳过）。"""
        return self.intent == _OTHERS


def try_rule_classify(question: str) -> IntentResult | None:
    """明确医疗、独立科普、整句闲聊走规则；有歧义时仍由模型判定。"""
    text = (question or "").strip()
    if not text:
        return None
    if education_topic(text):
        return IntentResult(_MEDICAL, _RULE_CONFIDENCE, "rule", "通用健康知识问题")
    if _AMBIGUOUS.search(text) and not re.search(
        r"呼吸困难|胸痛|自杀|自伤|昏迷|过量|中毒|大出血|我(?:最近|现在|有点)?(?:头疼|头痛|发热|头晕)", text,
    ):
        return None
    hit = next((w for w in _MEDICAL_KEYWORDS if w in text), None)
    if hit is None:
        if is_plain_chat(text):
            return IntentResult(_OTHERS, 1.0, "rule", "独立闲聊")
        return None
    return IntentResult(
        intent=_MEDICAL,
        confidence=_RULE_CONFIDENCE,
        source="rule",
        reason=f"命中医疗关键词: {hit}",
    )


_UNMARKED_FORBIDDEN = (
    "<!--",
    FINAL_MARKER,
    _MEDICAL_MARKER,
    _EDUCATION_MARKER,
    "<think",
    "</think",
    "<tool_call",
    "<function_call",
    "<invoke",
)
_MEDICAL_ADVICE_RE = re.compile(
    r"就医|急诊|120|急救|医院|诊断|确诊|服药|用药|剂量|毫克|mg|处方|产科|破水|症状|禁忌|遵医嘱|平卧",
    re.IGNORECASE,
)


def _is_clean_unmarked_reply(raw: str) -> bool:
    text = raw.strip()
    if not text:
        return False
    lowered = text.lower()
    return not any(token.lower() in lowered for token in _UNMARKED_FORBIDDEN)


def _looks_like_medical_advice(text: str) -> bool:
    return bool(_MEDICAL_ADVICE_RE.search(text))


def _format_gate_history(history: list[dict[str, Any]]) -> str:
    lines = []
    for item in history[-4:]:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            label = "用户" if role == "user" else "助手"
            lines.append(f"{label}：{content[:120]}")
    return "\n".join(lines)


class IntentClassifier:
    """意图识别器：医疗关键词、完整闲聊规则和 LLM 兜底判断。

    医学安全优先：判断失败或不确定时一律降级为 medical（不跳过检索），
    宁可多检索一次 Mem0，也不丢医疗问题。
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        timeout: float | None = None,
        chat_reasoning_effort: Optional[str] = "none",
    ) -> None:
        self.answer_instructions = ""
        self.llm_client = llm_client or LLMClient()
        self.timeout = (
            timeout
            if timeout is not None
            else float(os.getenv("INTENT_CLASSIFIER_TIMEOUT", "15"))
        )
        self.chat_reasoning_effort = chat_reasoning_effort

    async def classify(self, question: str) -> IntentResult:
        """对用户输入进行意图识别。

        Args:
            question: 用户原始输入。

        Returns:
            IntentResult：intent 为 medical 或 others。
            确定性规则命中时不调用分类模型。
            任何异常（超时、JSON 解析失败、网络错误）均降级为 medical。
        """
        rule_result = try_rule_classify(question)
        if rule_result is not None:
            return rule_result

        return await self._classify_json(question, [])

    async def _classify_json(
        self,
        question: str,
        history: list[dict[str, Any]],
        *,
        timeout: float | None = None,
    ) -> IntentResult:
        try:
            gate_history = _format_gate_history(history)
            if gate_history:
                prompt = PromptLoader.render("memory/intent_gate.j2", question=question, history=gate_history)
            else:
                prompt = PromptLoader.render("memory/intent_gate.j2", question=question)
            raw = await asyncio.wait_for(
                self.llm_client.chat(
                    [
                        {
                            "role": "system",
                            "content": "你是医疗助手的意图识别模块，仅输出 JSON。",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                    reasoning_effort="none",
                ),
                timeout=self.timeout if timeout is None else timeout,
            )
            return self._normalize(json.loads(raw))
        except (asyncio.TimeoutError, json.JSONDecodeError, KeyError) as exc:
            return self._fallback(reason=f"意图识别失败: {exc}")
        except Exception as exc:
            return self._fallback(reason=f"意图识别异常: {exc}")

    async def classify_or_answer(
        self,
        question: str,
        history: list[dict[str, Any]],
        on_content: Optional[Callable[[str], None]] = None,
        on_analyzing: Optional[Callable[[], None]] = None,
        *, qq_group: bool = False,
    ) -> IntentResult:
        """一次生成完成开放式意图识别和非医疗作答。只有正文标记之后才允许推流。"""
        prompt = PromptLoader.render(
            "memory/intent_or_answer.j2", medical=_MEDICAL_MARKER, general=FINAL_MARKER, qq_group=qq_group,
            education=_EDUCATION_MARKER if not qq_group and not history else "",
        )
        if history and not qq_group:
            prompt += "\n" + PromptLoader.load("memory/history_sources.j2")
        messages = [{"role": "system", "content": prompt + self.answer_instructions}]
        messages.extend(
            {"role": item["role"], "content": item["content"]}
            for item in history[-8:]
            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str)
        )
        messages.append({"role": "user", "content": question})
        router = StreamTokenRouter(on_content=on_content, require_final_marker=True)

        def notify_once(_token: str) -> None:
            nonlocal on_analyzing
            if on_analyzing and not router.content_started:
                on_analyzing()
                on_analyzing = None

        # 此调用可能生成完整长回答，沿用上游读超时和主图请求超时。
        # 单独 classify() 使用的短分类超时不能截断程序、长文等正文。
        options: Dict[str, Any] = {}
        if self.chat_reasoning_effort:
            options["reasoning_effort"] = self.chat_reasoning_effort
        complete = True
        try:
            if on_content:
                response = await self.llm_client.chat_with_tools_stream(
                    messages=messages, tools=None, temperature=0.3,
                    on_content_token=router.on_content_token,
                    on_reasoning_token=notify_once,
                    **options,
                )
                raw = response.content or ""
                complete = response.finish_reason == "stop" and not response.tool_calls
            else:
                raw = await self.llm_client.chat(messages, temperature=0.3, **options)
        except Exception as exc:
            if router.content_started:
                raise
            return self._fallback(reason=f"分流失败 ({type(exc).__name__})")
        if complete and not qq_group and not history and raw.strip() == _EDUCATION_MARKER:
            return IntentResult(_MEDICAL, _RULE_CONFIDENCE, "llm", "单项日常科普", general_education=True)
        if raw.strip() == _MEDICAL_MARKER:
            return IntentResult(_MEDICAL, _RULE_CONFIDENCE, "llm", "健康咨询")
        if raw.lstrip().startswith(FINAL_MARKER):
            reply = strip_final_marker(raw)
            if reply:
                if on_content and not router.content_started:
                    on_content(reply)
                return IntentResult(_OTHERS, 1.0, "llm", "直接回答非医疗问题", reply=reply)
        if router.content_started:
            raise ValueError("Inconsistent response after first token")
        if complete and _plain_calculation(question, messages[1:-1], raw.strip()):
            reply = raw.strip()
            if on_content:
                on_content(reply)
            return IntentResult(_OTHERS, 1.0, "rule", "纯算术回答", reply=reply)
        from mediZJ.swarm.turn_policy import urgent_input

        if complete and not urgent_input(question) and _is_clean_unmarked_reply(raw):
            verified = await self._classify_json(
                question, messages[1:-1], timeout=min(self.timeout, 8.0),
            )
            if verified.source == "llm" and verified.intent == _OTHERS and verified.confidence >= 0.7:
                reply = raw.strip()
                if not _looks_like_medical_advice(reply):
                    if on_content:
                        on_content(reply)
                    return IntentResult(
                        _OTHERS, verified.confidence, "llm", verified.reason or "直接回答非医疗问题", reply=reply,
                    )
                return IntentResult(
                    _OTHERS, verified.confidence, "llm", verified.reason or "非医疗对话", reply="",
                )
            if verified.source == "llm" and verified.intent == _MEDICAL:
                return IntentResult(_MEDICAL, verified.confidence, "llm", verified.reason or "健康咨询")
        return self._fallback(reason="未收到可识别的分流标记")

    @staticmethod
    def _normalize(raw: Dict[str, Any]) -> IntentResult:
        """校验并归一化 LLM 输出；未知意图/缺字段时保守兜底为 medical。"""
        intent = str(raw.get("intent", ""))
        if intent not in _VALID_INTENTS:
            return IntentResult(
                intent=_MEDICAL,
                confidence=0.0,
                source="fallback",
                reason=f"未知意图值: {intent!r}",
            )
        try:
            confidence = max(0.0, min(1.0, float(raw.get("confidence", 0.0))))
        except (TypeError, ValueError):
            confidence = 0.0
        return IntentResult(
            intent=intent,
            confidence=confidence,
            source="llm",
            reason=str(raw.get("reason", "")).strip(),
        )

    @staticmethod
    def _fallback(reason: str) -> IntentResult:
        return IntentResult(
            intent=_MEDICAL,
            confidence=0.0,
            source="fallback",
            reason=reason,
        )
