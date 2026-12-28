"""将真实执行节点投影成可公开的思考摘要，实时流和历史回放使用同一份白名单。"""
from typing import Any, Optional

from mediZJ.swarm.intent_classifier import EDUCATION_TOPICS
from mediZJ.swarm.turn_policy import WARNING

# 用户端只需要回答、问卷和健康任务事件。内部推理原文、工具入参、
# 跟踪信息和并行分支的草稿都不进入用户端的流。
PUBLIC_EVENTS = frozenset({
    "agent_content_delta", "agent_questionnaire", "agent_questionnaire_cancelled",
    "task_started", "risk_update", "safety_warning", "waiting_confirmation", "task_completed",
})
_WORK = {
    "consultation_agent": "consult",
    "diagnostic_agent": "assess",
    "research_agent": "research",
}
_TOPICS = EDUCATION_TOPICS | {"advice"}
_STAGES = _TOPICS | set(_WORK.values()) | {
    "verify", "safety", "image", "analyze", "medical", "chat", "clarify", "confirmed", "decompose", "followup",
    "search", "searched", "unavailable", "compose", "synthesize",
}


class ChatProgress:
    """仅输出有限的步骤标识及真实的条数/轮次，每步只发一次。"""

    def __init__(self) -> None:
        self._seen: set[tuple[str, Optional[int]]] = set()

    def observe(self, event: str, envelope: dict[str, Any]) -> Optional[dict[str, Any]]:
        data = envelope.get("data", envelope)
        if not isinstance(data, dict):
            return None
        stage, count = self._classify(event, str(envelope.get("source_agent")), data)
        if not isinstance(stage, str) or stage not in _STAGES:
            return None
        if type(count) is not int or not 0 <= count <= 100:
            count = None
        if stage == "consult" and (("search", None) in self._seen or ("compose", None) in self._seen):
            return None
        key = (stage, count)
        if key in self._seen:
            return None
        self._seen.add(key)
        return {"stage": stage, **({"count": count} if count is not None else {})}

    @staticmethod
    def _classify(event: str, agent: str, data: dict[str, Any]) -> tuple[Any, Any]:
        if event == "thinking_progress":  # 已保存的新版本事件
            return data.get("stage"), data.get("count")
        if event == "intent_classified":
            return ("chat" if data.get("intent") == "others" else "medical"), None
        if event == "agent_tool_step":
            if data.get("tool_name") == "question_for_user" and data.get("status") == "completed":
                return "confirmed", data.get("iteration")
            if data.get("tool_name") == "search_knowledge":
                if data.get("success") is False:
                    return "unavailable", None
                return "searched", data.get("hit_count")
        if event == "agent_start":
            return _WORK.get(agent), None
        if event == "agent_thinking":
            phase = data.get("phase")
            if phase == "clarify" and data.get("status") != "skipped":
                return "clarify", data.get("iteration")
            if phase == "decompose":
                if data.get("status") == "skipped":
                    topic = data.get("topic")
                    return (topic if isinstance(topic, str) and topic in _TOPICS else "followup"), None
                return "decompose", None
            if phase == "synthesize":
                return "synthesize", None
            return _WORK.get(agent), None
        return None, None


def public_replay(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """兼容旧版原始事件。回放正文、引用和追问建议均由消息本身提供。"""
    tracker = ChatProgress()
    result = []
    for item in events:
        if not isinstance(item, dict) or not isinstance(item.get("data"), dict):
            continue
        if item.get("event") == "immediate_warning":
            result.append({"event": "immediate_warning", "data": {"message": WARNING}})
            continue
        step = tracker.observe(item.get("event", ""), item["data"])
        if step:
            result.append({"event": "thinking_progress", "data": step})
    return result
