"""单一主诉的首轮问卷。只确定要收集哪些事实，不据此诊断或排除危险。"""

import re
from typing import Any, Mapping

from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.lgraph.decompose_rules import standalone_question
from mediZJ.swarm.intent_classifier import education_topic, is_plain_chat
from mediZJ.swarm.turn_policy import URGENT_CHOICE, review_reason

_PAIN = re.compile(
    r"(?:请问|你好)?[，,]?(?:我(?:的)?|本人)?(?:现在)?(?:有点儿?|有些)?"
    r"(?P<where>头部?|脑袋|嗓子|喉咙|咽喉|咽|肚子|腹部?)"
    r"(?:有点儿?|有些|很|好|特别|挺|太)?[疼痛](?:得很|了)?[啊呀呢哇哦]?"
    r"(?:[，,]?(?:该)?(?:怎么办|怎么缓解|如何缓解|要紧吗))?[呢啊呀]?[！!？?。~～…]*"
)

# 题干只在问卷中展示。未选中的症状不会拼入模型输入或检索词。
_DANGER = {
    "头痛": "突发剧烈头痛、近期头部受伤、抽搐、意识异常、肢体或面部麻木无力、说话或行走困难、"
    "视力丧失、高热或颈部僵硬",
    "咽痛": "呼吸困难、吸气时有尖锐声、无法吞咽、口水咽不下或症状严重且迅速加重",
    "腹痛": "突发剧烈腹痛、呕血、黑便或大量便血、完全无法排尿或排便排气、呼吸困难",
}
_NEGATIVE = "以上都没有"
_DURATION = ("今天开始", "已持续几天")
_SEVERITY = ("较轻，基本不影响活动", "中等，影响活动")
_ALONE = "仅此症状，无其他情况"
_NAUSEA = "另有恶心，没有呕吐"


def intake_topic(state: Mapping[str, Any]) -> str:
    """只在独立主诉或单纯寒暄、科普之后使用。未知历史和医疗上下文保留原流程。"""
    match = _PAIN.fullmatch("".join(state.get("question", "").split()))
    if not match or not standalone_question({**state, "recent_history": []}) or review_reason(state):
        return ""
    history = state.get("recent_history")
    if not isinstance(history, list) or len(history) % 2:
        return ""
    for index, message in enumerate(history):
        if (not isinstance(message, dict) or message.get("images")
                or message.get("role") != ("assistant" if index % 2 else "user")):
            return ""
        if index % 2 == 0:
            text = message.get("content")
            if not isinstance(text, str) or not (is_plain_chat(text) or education_topic(text)):
                return ""
    where = match["where"]
    if where.startswith(("头", "脑")):
        return "头痛"
    return "腹痛" if where.startswith(("肚", "腹")) else "咽痛"


def questionnaire(topic: str) -> dict[str, Any]:
    def choice(header: str, text: str, *options: str) -> dict[str, Any]:
        return {
            "type": "enum", "required": True, "header": header, "text": text,
            "options": [{"label": label} for label in options],
        }

    danger = choice(
        "危险信号", f"有没有以下情况？{_DANGER[topic]}。如有，请立即呼叫急救或前往急诊，不要等待回复。",
        URGENT_CHOICE, _NEGATIVE, "不能确定",
    )
    danger["options"][0]["urgent"] = True
    other = [_ALONE]
    if topic == "头痛":
        other.append(_NAUSEA)
    return {"questions": [
        danger,
        choice("时间", f"这次{topic}从什么时候开始？", *_DURATION, "更久或反复发作", "不确定"),
        choice("程度", "现在痛到什么程度？", *_SEVERITY, "剧烈或正在加重", "不确定"),
        choice("其他情况", "还有其他症状吗？如为儿童、孕产期、有重要病史或正在用药，请选“有其他情况或不确定”。",
               *other, "有其他情况或不确定"),
    ]}


def confirmed_symptoms(state: Mapping[str, Any]) -> str:
    """仅接受本图首轮问卷的完整白名单组合。自由文本、冲突及漏答交回常规澄清。"""
    topic = state.get("intake_topic")
    rounds = state.get("clarify_rounds") or []
    if topic not in _DANGER or len(rounds) != 1 or state.get("clarify_round") != 1:
        return ""
    answers = rounds[0].get("answers") or {}
    if (set(answers) != {"q0", "q1", "q2", "q3"} or answers["q0"] != _NEGATIVE
            or answers["q1"] not in _DURATION or answers["q2"] not in _SEVERITY
            or (answers["q3"] != _ALONE and not (topic == "头痛" and answers["q3"] == _NAUSEA))):
        return ""
    return topic + (" 伴恶心" if answers["q3"] == _NAUSEA else "")


# 只有原文含完整的适用条件、措施和急诊提示，才可用对应的短答。
# 不根据文件名或相似度单独放行，资料变更、冲突或缺行时照常生成并复核。
_REQUIRED_LINES = {
    "头痛": {
        "三、头痛（Headache）",
        "1. 危险征象（需立即就医）",
        '- "有生以来最严重的头痛"（雷击样头痛）',
        "- 头痛伴随高热（>39°C）、颈部僵硬（脑膜炎征象）",
        "- 头痛伴随神经系统症状：意识改变、肢体无力、言语不清、视力障碍、癫痫发作",
        "- 轻中度头痛：休息、放松、避免诱因（压力、睡眠不足、脱水）",
        "4. 何时就医",
        "- 头痛模式改变（频率、强度、性质）",
        "- 头痛影响日常生活",
    },
    "腹痛": {
        "六、腹痛",
        "1. 危险腹痛（需紧急就医）",
        "- 突发剧烈腹痛（如刀割样）",
        "- 腹痛伴随呕血、便血、黑便",
        "3. 自我处理（轻度腹痛）",
        "- 记录疼痛部位、性质、伴随症状",
        "- 如腹痛加重或持续，及时就医",
    },
}


def grounded_draft(state: Mapping[str, Any], refs: list[dict[str, Any]]) -> str:
    """使用当前检索结果的真实编号。生成的文字须经同一独立复核后才能对外显示。"""
    topic = state.get("intake_topic")
    if topic not in _REQUIRED_LINES or not confirmed_symptoms(state):
        return ""
    answers = state["clarify_rounds"][0]["answers"]
    mild = answers["q2"] == _SEVERITY[0]
    if topic == "腹痛" and not mild:
        return ""
    sources = [r for r in refs if r.get("type") != "disease_classification"]
    if len(sources) != 1 or sources[0].get("doc_id") != "lifestyle_05_symptoms_emergency":
        return ""
    source = sources[0]
    lines = {line.strip() for line in (source.get("content") or "").splitlines()}
    if not _REQUIRED_LINES[topic].issubset(lines):
        return ""
    return PromptLoader.render(
        "swarm/symptom_advice.j2", topic=topic, index=source["index"], mild=mild,
        recent=answers["q1"] == _DURATION[0], nausea=answers["q3"] == _NAUSEA,
    ).strip()
