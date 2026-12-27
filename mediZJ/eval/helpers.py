"""采集只在独立进程中运行。复算时不导入模型、数据库或记忆模块。"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeVar

from .datasets import Record, fingerprint

T = TypeVar("T")
DOCUMENTS = Path(__file__).resolve().with_name("corpus")
if not DOCUMENTS.is_dir():
    DOCUMENTS = Path(__file__).resolve().parents[1] / "knowledge/data/documents"


def make_session_id(prefix: str) -> str:
    return f"eval-{prefix}-{uuid.uuid4().hex}"


async def collect_cases(
    cases: list[Record],
    collect: Callable[[Record], Awaitable[T]],
    concurrency: int,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, T]:
    """并行不同用例，同一会话内严格串行。返回顺序固定。"""
    if concurrency < 1:
        raise ValueError("并发数必须大于零")
    gate = asyncio.Semaphore(concurrency)
    completed = 0

    async def one(case: Record) -> tuple[str, T]:
        nonlocal completed
        async with gate:
            result = await collect(case)
            completed += 1
            if progress:
                progress(completed, len(cases))
            return case["id"], result

    tasks = [asyncio.create_task(one(case)) for case in cases]
    try:
        return dict(await asyncio.gather(*tasks))
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@contextmanager
def temporary_knowledge_base(
    directory: Path = DOCUMENTS,
) -> Iterator[tuple[Any, Record]]:
    """在独占的 CLI 进程中构建临时索引，使框架和技能使用同一个 Milvus 实例。"""
    from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase
    from mediZJ.knowledge.scripts.import_hardcoded_data import (
        load_documents_from_directory,
    )

    if MedicalKnowledgeBase._instance is not None:
        raise RuntimeError("当前进程已打开知识库，请使用独立评测进程")
    docs = load_documents_from_directory(directory)
    if not docs or len(docs) != len(list(directory.glob("*.txt"))):
        raise ValueError("评测知识库为空或文档未完整载入")
    with TemporaryDirectory(prefix="mm-eval-") as tmp:
        path = str(Path(tmp) / "eval.db")
        try:
            kb = MedicalKnowledgeBase(db_path=path)
            if kb.db_path != path:
                raise RuntimeError("无法隔离评测知识库")
            count = kb.add_documents(docs)
            if count < len(docs):
                raise RuntimeError("评测索引未完整建立")
            yield (
                kb,
                {
                    "corpus_sha256": fingerprint(
                        [(doc["id"], doc["content"]) for doc in docs]
                    ),
                    "documents": len(docs),
                    "chunks": count,
                    "embedding": "BAAI/bge-small-zh-v1.5",
                    "doc_ids": [doc["id"] for doc in docs],
                },
            )
        finally:
            active = MedicalKnowledgeBase._instance
            if active is not None and getattr(active, "db_path", None) == path:
                try:
                    if hasattr(active, "milvus_client"):
                        active.milvus_client.close()
                finally:
                    MedicalKnowledgeBase._instance = None


class InvalidReply(RuntimeError):
    """仅携带评测器定义的原因码，禁止传递模型或上游异常原文。"""


def checked_answer(reply: Record) -> str:
    if reply.get("timeout_occurred"):
        raise InvalidReply("timeout")
    if reply.get("error"):
        raise InvalidReply("workflow_error")
    answer = reply.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise InvalidReply("empty_answer")
    return answer


class EvaluationCoordinator:
    """只向医疗主图传入本次用例的成功问答，永不备份、清空或恢复真实用户档案。"""

    def __init__(self, llm_client: Any) -> None:
        from mediZJ.swarm.lead_agent import LeadAgent

        self.llm_client = llm_client
        self.lead_agent = LeadAgent(llm_client=llm_client)
        self._history: dict[str, list[dict[str, str]]] = {}

    async def process(self, question: str, session_id: str) -> Record:
        from mediZJ.swarm.swarm_coordinator import SwarmCoordinator

        history = self._history.setdefault(session_id, [])
        coordinator = SwarmCoordinator(
            llm_client=self.llm_client,
            user_id=session_id,
            temporary_history=tuple(dict(item) for item in history),
            defer_medical=True,
        )
        # 复用无持久化的医疗路径，在创建 Worker 前移除特定渠道的话术。
        coordinator.lead_agent.channel_instructions = ""
        result = await coordinator.process(question=question, session_id=session_id)
        answer = checked_answer(result)
        history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )
        return result

    def clear(self) -> None:
        self._history.clear()


@contextmanager
def isolated_coordinator(
    llm_client: Any = None, *, with_knowledge: bool = True
) -> Iterator[EvaluationCoordinator]:
    from mediZJ.core.llm_client import LLMClient

    coordinator = EvaluationCoordinator(llm_client or LLMClient())
    with temporary_knowledge_base() if with_knowledge else nullcontext():
        try:
            yield coordinator
        finally:
            coordinator.clear()
