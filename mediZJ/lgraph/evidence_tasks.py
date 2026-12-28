"""已澄清的通用指南问题。两个本地取证任务，共用现有工具权限和引用编号。"""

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


def evidence_tasks() -> list[dict[str, str]]:
    return [
        {
            "id": name,
            "type": "public_evidence",
            "assigned_agent": role,
            "description": title,
        }
        for role, (name, title) in _LOOKUPS.items()
    ]


def prepare_lookup(
    worker: Worker, registry: ToolRegistry, state: AgentState
) -> dict[str, Any]:
    """工具和条数由服务端确定，不接收模型或请求指定的工具名、参数。"""
    role = state.get("agent_id", "")
    if role != worker.agent_id or role not in _LOOKUPS:
        raise ValueError("invalid evidence role")
    name = _LOOKUPS[role][0]
    if (
        state.get("subtask_id") != name
        or state.get("subtask_type") != "public_evidence"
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
    # 原问题保留适用条件。两路合计至多六篇。
    call = {
        "id": f"lookup_{role}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(
                {"query": state["question"], "max_results": 3},
                ensure_ascii=False,
            ),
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
    refs = []
    for ref in state.get("references", []):
        content = ref.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        excerpt = evidence_excerpt(state["question"], content)
        if excerpt:
            refs.append({**ref, "content": excerpt, "snippet": excerpt[:200]})
    return {"references": refs, "completed": True, "iterations": 1}
