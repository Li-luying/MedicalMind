"""Tests for task follow-ups without running providers or creating personal data."""

from unittest.mock import AsyncMock

import pytest

from mediZJ.api.models.task import HealthTaskCreate, TaskStatus, TaskType
from mediZJ.api.services import chat_context
from mediZJ.api.services.image_analyzer import ImageAnalysisError, ImageAnalyzer
from mediZJ.api.services.task_service import TaskService
from mediZJ.memory.session_db import SessionDB


@pytest.fixture
def tasks(tmp_path, monkeypatch):
    db = object.__new__(SessionDB)
    db.__init__(str(tmp_path / "tasks.db"))
    owner = db.get_or_create_user("owner")["user_id"]
    service = TaskService(db)
    monkeypatch.setattr(chat_context, "TaskService", lambda: service)
    return service, owner


def test_chat_resolves_verified_triage_and_rejects_wrong_owner_or_deleted_task(tasks):
    tasks, owner = tasks
    task = tasks.create(owner, HealthTaskCreate(
        task_type=TaskType.TRIAGE, input_snapshot={"symptom": "示例症状"}
    ), status=TaskStatus.PROCESSING)
    context = {"triage_task_id": task.task_id, "symptom": "过期草稿"}
    with pytest.raises(chat_context.ChatContextError):
        chat_context.question_with_task("请解释", context, owner)
    tasks.update(task.task_id, owner, status="completed", result={"urgency": "示例提示"})
    question = chat_context.question_with_task("请解释", context, owner)
    assert "示例症状" in question and "示例提示" in question and "过期草稿" not in question
    assert context["task_id"] == task.task_id
    assert context["task_type"] == "triage"
    with pytest.raises(chat_context.ChatContextError):
        chat_context.question_with_task("请解释", context, "other")
    tasks.delete(task.task_id, owner)
    with pytest.raises(chat_context.ChatContextError):
        chat_context.question_with_task("请解释", context, owner)


def test_chat_uses_only_selected_original_knowledge_sources(tasks):
    tasks, owner = tasks
    task = tasks.create(owner, HealthTaskCreate(
        task_type=TaskType.KNOWLEDGE_SEARCH
    ), status=TaskStatus.PROCESSING)
    sources = [{"doc_id": "a", "snippet": "原始内容"}, {"doc_id": "b", "snippet": "未选中"}]
    tasks.update(task.task_id, owner, status="completed", result={"sources": sources, "query": "示例检索"})
    context = {"knowledge_search_id": task.task_id, "citations": [{"doc_id": "a", "snippet": "旧内容"}]}
    question = chat_context.question_with_task("继续提问", context, owner)
    assert "原始内容" in question and "示例检索" in question
    assert "旧内容" not in question and "未选中" not in question
    assert context["citations"] == sources[:1]
    for invalid in ([], [{"doc_id": "missing"}], [{"doc_id": []}], None):
        with pytest.raises(chat_context.ChatContextError):
            chat_context.question_with_task("继续提问", dict(context, citations=invalid), owner)


def test_vision_settings_do_not_change_other_clients(monkeypatch):
    import os

    monkeypatch.setenv("LLM_MODEL_NAME", "text-example")
    monkeypatch.setenv("VISION_MODEL_NAME", "image-example")
    monkeypatch.setenv("VISION_BASE_URL", "https://vision.invalid")
    monkeypatch.setenv("VISION_API_KEY", "test-key")
    monkeypatch.setenv("VISION_TEMPERATURE", "0")

    def init_client(*_args):
        assert os.environ["LLM_MODEL_NAME"] == "text-example"
        return object()

    monkeypatch.setattr("mediZJ.core.llm_client._get_shared_openai_client", init_client)
    vision = ImageAnalyzer()._get_client()
    assert vision.model_name == "image-example"
    assert vision.temperature == 0


@pytest.mark.asyncio
async def test_vision_partial_failure_is_not_an_answer(monkeypatch):
    analyzer = ImageAnalyzer()
    analyzer.api_key = "test"
    analyzer.base_url = "https://vision.invalid"
    client = AsyncMock()
    client.chat.side_effect = ["示例", RuntimeError("provider debug text")]
    monkeypatch.setattr(analyzer, "_get_client", lambda: client)
    monkeypatch.setattr(analyzer, "_image_to_base64", lambda _: "data:image/png;base64,AA==")
    with pytest.raises(ImageAnalysisError, match="第 2 张") as failure:
        await analyzer.analyze(["one.png", "two.png"], "示例")
    assert "provider debug text" not in str(failure.value)
