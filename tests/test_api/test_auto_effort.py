"""低档和自动档只加速新会话中的独立寒暄及明确的低风险科普。"""

import pytest

from mediZJ.api.models.chat import ChatRequest
from mediZJ.api.services.chat_service import _resolve_chat_effort, _resolve_effort
from mediZJ.swarm.intent_classifier import try_rule_classify


@pytest.mark.parametrize("question", [
    "你好！", "你能做什么？", "谢谢你", "怎样改善睡眠质量",
    "请问，怎样才能提高睡眠质量？", "成年人每天需要睡多少个小时",
    "每天应该喝多少水", "成人每天运动多久合适", "什么是糖尿病？",
    "高血压患者饮食注意事项", "高血压患者平时饮食上要注意哪些方面", "如何预防近视",
])
def test_auto_standalone_whitelist(question):
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="auto")) == "none"
    assert _resolve_effort(ChatRequest(question=question)) == "none"
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="low")) == "none"
    rule = try_rule_classify(question)
    assert rule is not None
    assert rule.intent == ("others" if question in {"你好！", "你能做什么？", "谢谢你"} else "medical")


@pytest.mark.parametrize("question", [
    "你好，我胸痛，呼吸困难", "我最近失眠，怎样改善睡眠质量？",
    "服用对乙酰氨基酚有哪些注意事项", "对乙酰氨基酚注意事项", "儿童服用对乙酰氨基酚有哪些注意事项",
    "服用布洛芬有哪些注意事项", "布洛芬能吃几片？", "血压正常值是多少",
    "怎么改善睡眠质量，另外帮我看看用药", "高血压患者平时饮食要注意什么？我头晕",
    "孕妇每天应该喝多少水", "如何预防近视以及怎么治疗", "请写一个排序算法", "那我呢？",
])
def test_uncertain_or_personal_keeps_selected_budget(question):
    assert _resolve_effort(ChatRequest(question=question)) == "low"
    assert _resolve_effort(ChatRequest(question=question, reasoning_effort="auto")) == "high"


@pytest.mark.parametrize("extra", [
    {"session_id": "continued"}, {"context": {"task_id": "abc"}},
    {"context": {"safety_flags": ["risk"]}}, {"context": {"future_flag": True}},
    {"images": ["report.jpg"]},
])
def test_auto_requires_standalone_turn(extra):
    request = ChatRequest(question="怎样改善睡眠质量", reasoning_effort="auto", **extra)
    assert _resolve_effort(request) == "high"
    assert _resolve_effort(ChatRequest(question=request.question, **extra)) == "low"


@pytest.mark.parametrize("effort", ["none", "medium", "high", "xhigh"])
def test_preserves_fixed_effort(effort):
    for question in ("怎样改善睡眠质量", "我头晕"):
        assert _resolve_effort(ChatRequest(question=question, reasoning_effort=effort)) == effort


def test_old_clients_sending_null_get_same_policy_as_omission():
    for question, expected in (("你好", "none"), ("我头晕", "low")):
        assert _resolve_effort(ChatRequest(question=question, reasoning_effort=None)) == expected


@pytest.mark.parametrize(("effort", "expected"), [
    (None, "none"),
    ("auto", "none"),
    ("low", "none"),
    ("none", "none"),
    ("medium", "medium"),
    ("high", "high"),
    ("xhigh", "xhigh"),
])
def test_chat_effort_disables_reasoning_unless_explicitly_raised(effort, expected):
    assert _resolve_chat_effort(ChatRequest(question="你回复太慢了", session_id="s1", reasoning_effort=effort)) == expected
