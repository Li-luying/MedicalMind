"""从当前用户名下的健康任务恢复继续咨询的上下文。"""

import json
from typing import Any

from mediZJ.api.models.task import TaskStatus, TaskType
from mediZJ.api.services.task_service import TaskNotFoundError, TaskService
from mediZJ.core.prompt_loader import PromptLoader


class ChatContextError(ValueError):
    def __init__(self) -> None:
        super().__init__("关联记录不可用，请重新打开原记录或直接输入问题")


def question_with_task(question: str, context: dict[str, Any], user_id: str) -> str:
    """用服务端保存的分诊结果或选中来源补充问题，历史仍显示用户原文。"""
    triage = context.get("triage_task_id")
    search = context.get("knowledge_search_id")
    if not triage and not search:
        return question
    task_id = triage or search
    if (triage and search) or not isinstance(task_id, str):
        raise ChatContextError()
    try:
        task = TaskService().get(task_id, user_id)
    except TaskNotFoundError as exc:
        raise ChatContextError() from exc

    record: dict[str, Any]
    if triage:
        if task.task_type != TaskType.TRIAGE or task.status not in {
            TaskStatus.COMPLETED, TaskStatus.NEEDS_MEDICAL_ATTENTION
        }:
            raise ChatContextError()
        source = "症状分诊"
        record = {"symptom": task.input_snapshot.get("symptom"), "assessment": task.result}
    else:
        if task.task_type != TaskType.KNOWLEDGE_SEARCH or task.status != TaskStatus.COMPLETED:
            raise ChatContextError()
        selected = context.get("citations")
        if not isinstance(selected, list) or not selected:
            raise ChatContextError()
        sources = {
            item["doc_id"]: item for item in task.result.get("sources", [])
            if isinstance(item, dict) and item.get("doc_id")
        }
        try:
            citations = [sources[item["doc_id"]] for item in selected]
        except (KeyError, TypeError) as exc:
            raise ChatContextError() from exc
        source = "知识检索"
        record = {"query": task.result.get("query"), "citations": citations}
        context["citations"] = citations

    context.update(
        task_id=task.task_id, task_type=task.task_type.value, status=task.status.value,
        safety_flags=task.safety_flags,
    )
    return PromptLoader.render(
        "swarm/task_followup.j2", question=question, source=source,
        record=json.dumps(record, ensure_ascii=False),
    )
