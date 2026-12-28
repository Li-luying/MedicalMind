"""由服务端确认的双路本地任务，共用现有工具权限和引用编号。"""

import json
from typing import Any

from mediZJ.knowledge.evidence import evidence_excerpt
from mediZJ.lgraph.agent_state import AgentState
from mediZJ.lgraph.tool_registry import ToolRegistry, default_skill_prompt
from mediZJ.lgraph.worker import Worker

_LOOKUPS = {
    "research_agent": ("clinical_guideline", "指南依据与适用条件"),
    "consultation_agent": ("search_knowledge", "日常做法与注意事项"),
}
_SYMPTOM_LOOKUPS = {
    "diagnostic_agent": ("assess_risk", "检查已确认症状的风险信号"),
    "consultation_agent": ("search_knowledge", "查找就医提示与缓解措施"),
}


def evidence_tasks() -> list[dict[str, str]]:
    return _tasks("public_evidence", _LOOKUPS)


def symptom_tasks() -> list[dict[str, str]]:
    return _tasks("symptom_evidence", _SYMPTOM_LOOKUPS)


def _tasks(kind: str, lookups: dict[str, tuple[str, str]]) -> list[dict[str, str]]:
    return [
        {
            "id": name,
            "type": kind,
            "assigned_agent": role,
            "description": title,
        }
        for role, (name, title) in lookups.items()
    ]


def prepare_lookup(
    worker: Worker, registry: ToolRegistry, state: AgentState
) -> dict[str, Any]:
    """工具和条数由服务端确定，不接收模型或请求指定的工具名、参数。"""
    role = state.get("agent_id", "")
    kind = state.get("subtask_type")
    lookups = _SYMPTOM_LOOKUPS if kind == "symptom_evidence" else _LOOKUPS
    if role != worker.agent_id or role not in lookups:
        raise ValueError("invalid evidence role")
    name = lookups[role][0]
    if (
        state.get("subtask_id") != name
        or kind not in ("public_evidence", "symptom_evidence")
        or state.get("recent_history")
        or state.get("collected_info")
    ):
        raise ValueError("invalid evidence task")
    skill, _ = default_skill_prompt(registry, worker)
    if (
        not skill
        or (worker.allowed_skills is not None and skill not in worker.allowed_skills)
        or not registry.is_visible(name, skill, role)
    ):
        return {"error": "unavailable", "completed": True}
    # 只把服务端确定的检索词交给工具。问卷和个人资料不进入检索词。
    args = ({"symptoms": state["question"]} if name == "assess_risk"
            else {"query": state["question"], "max_results": 3})
    call = {
        "id": f"lookup_{role}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }
    return {
        "active_skill": skill,
        "iteration": 1,
        "tool_call_count": 0,
        "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
    }


def collect_excerpts(state: AgentState) -> dict[str, Any]:
    """仅传原文与元数据。保留相邻句，不按固定字数截断安全条件。"""
    if state.get("subtask_id") == "assess_risk":
        # 工具的低风险默认值不能排除急症，也不能直接作为结论发给用户。
        # 只允许已完成的检查进入简短答复，规则告警或异常一律保守处理。
        messages = state.get("messages") or []
        message = messages[-1] if messages else {}
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        try:
            result = json.loads(content) if isinstance(content, str) else None
        except ValueError:
            result = None
        if (not isinstance(result, dict) or result.get("error") or result.get("success") is False
                or result.get("risk_level") not in ("low", "medium")):
            return {"completed": True, "error": "risk_check", "references": []}
        note = "需尽快就医评估" if result["risk_level"] == "medium" else ""
        return {"completed": True, "iterations": 1, "references": [], "final_answer": note}
    refs = []
    for ref in state.get("references", []):
        content = ref.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        excerpt = evidence_excerpt(state["question"], content)
        if excerpt:
            refs.append({**ref, "content": excerpt, "snippet": excerpt[:200]})
    return {"references": refs, "completed": True, "iterations": 1}
