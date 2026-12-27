"""群聊只处理本条文本。复用项目的分流、知识检索和安全规则，隔离个人账号及记忆。"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable

from mediZJ.api.services.knowledge_service import (
    KnowledgeUnavailableError,
    search_knowledge,
)
from mediZJ.api.services.qq_group_policy import contains_private, emergency
from mediZJ.api.services.safety_service import SafetyGate, SafetyInput
from mediZJ.core.llm_client import LLMClient
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.swarm.intent_classifier import IntentClassifier, try_rule_classify

EMERGENCY_REPLY = "如果正在经历上述紧急情况，请立即联系当地急救服务，尽快到急诊就医。不要等待群内回复。"
PRIVATE_REPLY = "请先移除联系方式和身份信息，避免在群里公开个人隐私。"
_NOTICE = "\n仅供健康科普，不能替代医生诊疗。"
_CLINICAL = re.compile(
    r"诊断|确诊|患有|得了.{0,12}[病症炎]|用药|服用|停药|剂量|药物|处方|治疗|就医|"
    r"疾病|症状|高血压|糖尿病|感染|抑郁症|焦虑症|[癌瘤炎]|心悸|头痛|视力模糊|"
    r"\d+\s*(?:mg|毫克|毫升|片药|粒药)",
    re.I,
)


async def group_reply(
    question: str, *, on_medical: Callable[[str], Awaitable[str]] | None = None
) -> str:
    if emergency(question):
        return EMERGENCY_REPLY
    if contains_private(question):
        return PRIVATE_REPLY
    llm = LLMClient()
    route = try_rule_classify(question)
    if route is None:
        route = await IntentClassifier(llm).classify_or_answer(
            question, [], qq_group=True
        )
    medical = not route.skip_long_term
    if medical and on_medical:
        return await on_medical(question)
    answer = route.reply
    if not answer:
        references = []
        if medical:
            try:
                hits = await asyncio.to_thread(search_knowledge, question, 3)
                references = [hit.content[:600] for hit in hits]
            except KnowledgeUnavailableError:
                pass
        prompt = PromptLoader.render(
            "swarm/qq_group.j2", medical=medical, references=references
        )
        answer = await llm.chat(
            [
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ],
            temperature=0.3 if medical else 0.7,
        )
    return public_answer(answer, medical=medical)


def public_answer(answer: str, *, medical: bool, consultation: bool = False) -> str:
    """校验完整答复后才能分段。不得截断医疗建议中的风险提示或引用。"""
    answer = answer.strip()
    if not answer or re.search(
        r"</?(?:think|analysis|invoke|tool_call|reasoning|function|qqbot-)\b|<!--|\[\[MEDICAL\]\]|\[CQ:",
        answer,
        re.I,
    ):
        return "暂时无法回答，请稍后再试。"
    if contains_private(answer) or re.search(
        r"<@!?[^>]+>|@全体成员|@everyone\b|https?://|www\.", answer, re.I
    ):
        return "这条内容不适合公开转发。请保护好个人隐私。"
    # 问诊校验器将“就是”等断言视作可能的诊断。不要把“面试就是很累”
    # 这样的闲聊误报为诊断。医疗分支、风险内容和跨话题的用药建议仍需校验。
    if (medical or _CLINICAL.search(answer) or emergency(answer)) and (
        SafetyGate().evaluate(SafetyInput(generated_output=answer)).violations
    ):
        return (
            "这个问题需要医生结合具体情况评估，建议线下咨询。请勿在群里发送个人病历。"
        )
    if not consultation and len(answer) > 500:
        if medical:
            return "这个问题较复杂，群内不适合展开个人诊疗建议。请就具体情况咨询医生。"
        answer = answer[:496] + "…"
    if medical and not consultation:
        answer += "\n需要连续问诊，可以发送「417 开始问诊」。"
    return answer + (_NOTICE if medical else "")
