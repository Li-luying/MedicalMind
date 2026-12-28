"""保守识别独立的新问题、明确的延续及需要核对的问诊。"""
import re
from typing import Any, Mapping

from mediZJ.api.services.triage_rules import RED_FLAG_RULES
from mediZJ.swarm.intent_classifier import QUICK_TOPICS as QUICK_TOPICS
from mediZJ.swarm.intent_classifier import is_plain_chat, try_rule_classify

# 共用分诊词表。只产生条件式提醒，未命中不能据此判为无风险。
_URGENT = re.compile(
    "|".join(re.escape(term) for rule in RED_FLAG_RULES for term in rule.terms)
    + r"|雷击样头[痛疼]|(?:突发|突然)(?:剧烈|猛烈)(?:头|腹)[痛疼]"
    + r"|(?:头|肚子|腹部)突然(?:剧烈[疼痛]|[痛疼]得厉害)"
    + r"|(?:突发|突然)(?:视力丧失|看不见|说话不清|说不清话|单侧肢体无力)|无法吞咽|咽不下口水"
)
_NEGATED = re.compile(r"(?:没有|无|未见|并无|否认|不伴|排除)(?:出现|明显|任何|持续|发生)?$")
_GENERAL = re.compile(
    rf"(?:请问)?(?:(?:什么是|科普|介绍一下|翻译|如何预防)(?:{_URGENT.pattern})|"
    rf"(?:{_URGENT.pattern})(?:的定义|的含义|是什么意思|是什么))[。?？]?"
)
_MED_FOLLOWUP = re.compile(r"吃多久|吃多少|吃几|能吃吗|怎么吃|继续吃|服多久|停多久|换成|一天几次|一起吃|加量|减量|停掉")
_CHANGE = re.compile(r"新问题|换个问题|另外|现在又|新出现|还出现|加重|恶化|突然|刚刚|怀孕|孕妇|宝宝|儿童|小孩|家人|父亲|母亲|爸爸|妈妈")
_MEDICATION = re.compile(
    r"药|剂量|禁忌|相互作用|副作用|服用|能吃几|吃几[片粒]|过量|过敏|布洛芬|阿司匹林|"
    r"对乙酰氨基酚|头孢|阿莫西林|胰岛素|二甲双胍|华法林|他汀|沙坦|普利|\d+\s*(?:mg|毫克|片|粒)",
    re.I,
)
_CONTINUE = re.compile(
    r"(?:(?:那|那么|这种情况|这样|接下来|平时|还|是否|我)(?:我|还)?){0,2}"
    r"(?:需要忌口吗|要注意什么|需要注意什么|需要复查吗|多久复查|要多久|一般多久能好|"
    r"怎么办|为什么|怎么缓解|怎么预防|该怎么办|能运动吗|可以运动吗|能吃什么|"
    r"(?:想|能不能|可以)?吃(?:点|什么)药(?:缓解)?(?:可以吃点什么|吗)?|要吃多久|需要去医院吗|可以详细说说吗|能再解释一下吗)"
)
WARNING = "如果提到的危险情况正在发生，请立即寻求当地急救服务，不要等待在线回复。"
URGENT_CHOICE = "有上述危险信号"


def urgent_input(text: str) -> bool:
    compact = "".join(text.split())
    if _GENERAL.fullmatch(compact):
        return False
    return any(not _NEGATED.search(compact[max(0, m.start()-14):m.start()]) for m in _URGENT.finditer(compact))


def recent_urgent_history(state: Mapping[str, Any]) -> bool:
    """检查最近两轮用户消息是否已处于急症上下文，避免继续弹出常规阻塞问卷。"""
    history = state.get("recent_history") or []
    user_messages = [
        m.get("content", "")
        for m in history
        if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    return any(urgent_input(text) for text in user_messages[-2:])


def urgent_answers(answers: Any) -> bool:
    """只检查已选中或填写的答案，不把问卷题干或未选中的选项当成症状。"""
    if not isinstance(answers, dict):
        return False
    return any(item == URGENT_CHOICE or urgent_input(item) for value in answers.values()
               for item in (value if isinstance(value, list) else [value]) if isinstance(item, str))


def _medicine_followup(state: Mapping[str, Any]) -> bool:
    question = state.get("question", "")
    if not _MED_FOLLOWUP.search(question):
        return False
    latest = (state.get("recent_history") or [])[-2:]
    return any(_MEDICATION.search(str(m.get("content", ""))) for m in latest if isinstance(m, dict))


def review_reason(state: Mapping[str, Any], *, swarm: bool = False) -> str:
    """确认个人安全、用药或多分支综合风险。缺少上下文时不推测个人情况。"""
    question = state.get("question", "")
    collected = state.get("collected_info") or ""
    text = f"{question}\n{collected}"
    if state.get("safety_flags") or urgent_input(question) or urgent_answers(state.get("clarify_answers")):
        return "safety"
    if _MEDICATION.search(text) or _medicine_followup(state):
        return "medication"
    if swarm or state.get("task_id") or (state.get("context") or {}).get("has_images"):
        return "complex"
    if collected or re.search(r"诊断|检查报告|化验|手术|妊娠|怀孕|婴儿|合并|伴有|并发|怎么治疗|严重吗", question):
        return "complex"
    return ""


def _previous_question(state: Mapping[str, Any]) -> str:
    previous = next((m.get("content") for m in reversed(state.get("recent_history") or [])
                     if isinstance(m, dict) and m.get("role") == "user"), None)
    return previous if isinstance(previous, str) else ""


def clear_followup(state: Mapping[str, Any], *, after_clarification: bool = False) -> bool:
    """仅明确延续上一医疗问题才可跳过澄清。孤立寒暄或上一轮内容不明均不算。"""
    if (state.get("clarify_round") or state.get("clarify_rounds") or state.get("collected_info")
            or state.get("intent") != "medical" or state.get("task_id") or state.get("safety_flags")
            or (state.get("context") or {}).get("has_images")
            or (not after_clarification and state.get("intent_source") != "rule"
                and state.get("intent_confidence", 0) < 0.95)):
        return False
    question = state.get("question", "").strip().rstrip("。？?")
    if len(question) > 60:
        return False
    previous = _previous_question(state)
    if not previous or is_plain_chat(previous) or urgent_input(previous) or _CHANGE.search(question) or urgent_input(question):
        return False
    rule = try_rule_classify(previous)
    if not rule or rule.intent != "medical":
        return False
    # 允许显式复述同一个症状，不将新症状误作承接词。
    repeated = re.match(r"^(胃疼|头痛|头疼|发烧|发热|咳嗽|腹泻|腹痛|头晕|失眠|恶心)", question)
    if repeated and repeated[0] in previous:
        question = question[repeated.end():]
    if not _CONTINUE.fullmatch(question):
        return False
    if not after_clarification and (_MEDICATION.search(previous) or _MEDICATION.search(question) or _MED_FOLLOWUP.search(question)):
        return False
    return True
