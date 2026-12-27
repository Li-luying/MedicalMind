"""会话级运行期（SessionRuntime）— 缓存 graph + checkpointer，支持 interrupt 恢复

LangGraph 的 MemorySaver 是内存态：interrupt 挂起后，第二次
ainvoke(Command(resume=...)) 必须复用同一个图对象 + 同一个 checkpointer，
否则线程状态丢失（LangGraphException: INTERRUPT）。

因此每个会话（SSE 流）持有一个 SessionRuntime：graph / memory_saver / config
三件套同生命周期。SSE 流结束时 release() 清理，防内存泄漏。
"""
import time
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, Callable, Optional
from loguru import logger

from mediZJ.swarm.swarm_coordinator import SwarmCoordinator


@dataclass
class SessionRuntime:
    """一次会话问答所需的运行期状态

    graph 为编译后的 SupervisorGraph（内部 MemorySaver 由 coordinator.build_graph
    构建），interrupt 挂起/恢复必须在同一 runtime 内完成。
    """
    coordinator: SwarmCoordinator
    graph: Any                       # CompiledStateGraph
    config: Dict[str, Any]           # {"configurable": {"thread_id": session_id}}
    initial_state: Dict[str, Any]    # SupervisorState 初始状态
    build_time: float = field(default_factory=time.time)
    session_id: str = field(default="")

    @classmethod
    def create(
        cls, coordinator: SwarmCoordinator, question: str, context: Dict[str, Any],
        session_id: str, start_time: datetime, event_callback: Callable,
        *, interactive: bool = True,
    ) -> "SessionRuntime":
        """由渠道管理生命周期。网页登记到 SSE 注册表，群聊只保留本人的内存断点。"""
        task_id = context.get("task_id")
        thread_id = f"{session_id}:task:{task_id}" if task_id else session_id
        return cls(
            coordinator=coordinator,
            graph=coordinator.build_graph(event_callback=event_callback, hitl_enabled=interactive),
            config={"configurable": {"thread_id": thread_id}},
            initial_state=coordinator.build_initial_state(question, context, session_id, start_time),
            session_id=session_id,
        )

    async def advance(self, answers: Optional[dict] = None) -> Dict[str, Any]:
        """首轮运行或在同一个图上恢复问卷。空字典也是一次有效的恢复。"""
        return await self.coordinator.run_graph(
            self.graph, self.initial_state, self.config, resume=answers,
        )


class SessionRuntimeRegistry:
    """每会话缓存 SessionRuntime，上限 LRU 淘汰（与 QuestionnaireManager 注册表同模式）"""

    def __init__(self, max_entries: int = 1000, ttl_seconds: float = 600.0):
        self._runtimes: Dict[str, SessionRuntime] = {}
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds

    def acquire(self, session_id: str) -> Optional[SessionRuntime]:
        """获取会话运行期（不存在返回 None）"""
        runtime = self._runtimes.get(session_id)
        if runtime is None:
            return None
        runtime.build_time = time.time()  # 刷新活动时间
        return runtime

    def store(self, runtime: SessionRuntime) -> None:
        """存入会话运行期（惰性 LRU：超上限时淘汰最久未活动项）"""
        if len(self._runtimes) >= self._max_entries:
            lru_sid = min(self._runtimes, key=lambda s: self._runtimes[s].build_time)
            logger.warning(f"SessionRuntime LRU eviction: {lru_sid}")
            self._runtimes.pop(lru_sid, None)
        self._runtimes[runtime.session_id] = runtime

    def release(self, session_id: str) -> None:
        """释放会话运行期（SSE 流结束/断开时调用）"""
        self._runtimes.pop(session_id, None)


# 全局会话运行期注册表（单事件循环，同步代码段内访问安全）
_runtimes_registry = SessionRuntimeRegistry()

# 会话级问卷答案信号队列（session_id -> asyncio.Queue）
# interrupt 挂起期间，POST /api/chat/answer 将答案放入队列，
# SSE 主循环消费后用 Command(resume=...) 驱动图恢复。
_answer_queues: Dict[str, asyncio.Queue] = {}
_pending_questions: Dict[str, str] = {}


def get_runtime(session_id: str) -> Optional[SessionRuntime]:
    """获取会话运行期"""
    return _runtimes_registry.acquire(session_id)


def store_runtime(runtime: SessionRuntime) -> None:
    """存入会话运行期"""
    _runtimes_registry.store(runtime)


def release_runtime(session_id: str) -> None:
    """释放会话运行期"""
    _runtimes_registry.release(session_id)


def get_answer_queue(session_id: str) -> asyncio.Queue:
    """获取（或创建）会话的问卷答案信号队列"""
    queue = _answer_queues.get(session_id)
    if queue is None:
        queue = asyncio.Queue(maxsize=1)
        _answer_queues[session_id] = queue
    return queue


def expect_answer(session_id: str, questionnaire_id: str) -> None:
    """在问卷发给浏览器前绑定本轮 ID，允许立即回答。"""
    if questionnaire_id:
        _pending_questions[session_id] = questionnaire_id


def put_answer(
    session_id: str, answers: Dict[str, Any], questionnaire_id: Optional[str] = None,
) -> bool:
    """一次只接收一份匹配当前问卷的回答，拒绝迟到或重复提交。"""
    queue = _answer_queues.get(session_id)
    if queue is None or queue.full():
        return False
    if _pending_questions.get(session_id) != questionnaire_id:
        return False
    queue.put_nowait(answers)
    _pending_questions.pop(session_id, None)
    return True


def clear_answer_queue(session_id: str) -> None:
    """清理会话答案队列（SSE 流结束/断开时调用）"""
    _answer_queues.pop(session_id, None)
    _pending_questions.pop(session_id, None)
