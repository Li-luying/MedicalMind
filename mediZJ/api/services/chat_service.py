"""问答服务：封装 process_with_swarm + 流式事件推送"""
import asyncio
import inspect
import json
import os
import uuid
from contextlib import AsyncExitStack, aclosing, asynccontextmanager
from weakref import WeakValueDictionary
from typing import Dict, Any, Optional, AsyncGenerator, List
from datetime import datetime
from loguru import logger

from starlette.requests import Request as StarletteRequest

from mediZJ.api.services import rag_strategy
from mediZJ.swarm.swarm_coordinator import SwarmCoordinator, split_marker_stream
from mediZJ.swarm.events import Event
from mediZJ.swarm.intent_classifier import education_topic, is_plain_chat, try_rule_classify
from mediZJ.core.llm_client import ReasoningEffort
from mediZJ.swarm.turn_policy import QUICK_TOPICS, WARNING, urgent_answers, urgent_input
from mediZJ.api.services.chat_context import ChatContextError, question_with_task
from mediZJ.api.services.chat_progress import ChatProgress, PUBLIC_EVENTS
from mediZJ.api.services.image_analyzer import ImageAnalysisError
from mediZJ.api.models.chat import DEFAULT_CHAT_EFFORT, ChatRequest, ChatResponse, Citation
from mediZJ.api.services.session_runtime import SessionRuntime
from mediZJ.core.questionnaire_manager import QuestionnaireManager
from mediZJ.memory.session_summary import DEFAULT_SESSION_SUMMARY_DIR
from mediZJ.memory.session_db import SessionDB
from mediZJ.memory.session_vector_store import SessionVectorStore

# 事件持久化目录（与 SessionSummaryManager 一致）
_SUMMARY_DIR = DEFAULT_SESSION_SUMMARY_DIR

_session_db = SessionDB()
_session_vectors: Optional[SessionVectorStore] = None


def _get_session_vectors() -> SessionVectorStore:
    """按需初始化会话向量库，避免 API 导入时加载模型。"""

    global _session_vectors
    if _session_vectors is None:
        _session_vectors = SessionVectorStore()
    return _session_vectors

# Trace 惰性导入
try:
    from mediZJ.trace.collector import TraceCollector
    _TRACE_AVAIL = True
except ImportError:
    _TRACE_AVAIL = False

# 问卷管理器注册表（session_id → QuestionnaireManager）
# 注：_managers/_manager_last_activity 的读写均发生在单一事件循环的同步代码段内
# （无 await 间隙），get_manager 的 check-then-act 在当前部署模型下是安全的；
# 若未来引入多 worker/多线程，需要改为加锁或迁移到外部存储。
_managers: Dict[str, QuestionnaireManager] = {}
_manager_last_activity: Dict[str, float] = {}

_TTL_SECONDS = 600  # 10 分钟未活动自动清理
_MAX_MANAGERS = 1000  # 最大条目数，超出 LRU 淘汰

# 单次问答请求总超时（秒），覆盖 process() 全流程。
# 默认 300s：高并发时请求会在 LLM 信号量上排队，
# 50 并发 × 16 路 LLM 上限的场景下 p99 延迟可达 200s 量级
_REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "300"))

# per-session 请求互斥锁：同会话并发请求排队执行，
# 防止短期记忆/turn_index/问卷管理器的写竞争
# 持锁方与排队的协程均持有强引用。最后一个请求退出后自动回收。
_session_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_session_owners: Dict[str, str] = {}


def _process_kwargs(
    coordinator: SwarmCoordinator,
    question: str,
    context: Dict[str, Any],
    session_id: str,
    trace_id: str,
) -> Dict[str, Any]:
    """构建处理参数，兼容旧扩展实现与测试替身。"""
    kwargs = {
        "question": question,
        "context": context,
        "session_id": session_id,
    }
    if "trace_id" in inspect.signature(coordinator.process).parameters:
        kwargs["trace_id"] = trace_id
    return kwargs


def _get_session_lock(session_id: str) -> asyncio.Lock:
    """获取（或创建）指定会话的请求互斥锁"""
    lock = _session_locks.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[session_id] = lock
    return lock


async def _restore_short_term(session_id: str, user_id: str) -> None:
    """续聊时从 SQLite 恢复全部历史到短期记忆（幂等，空才回填）

    服务重启或 TTL 过期后短期记忆清空，LeadAgent 拿不到历史上下文；
    从权威源 SQLite 重建完整消息历史，供 _retrieve_memories 节点消费。
    """
    from mediZJ.memory.short_term import ShortTermMemory
    memory = ShortTermMemory()
    if await memory.has_working_messages(session_id):
        return
    messages = await asyncio.to_thread(
        _session_db.get_recent_turns, session_id, user_id or "default", None
    )
    if messages:
        await memory.restore_session(session_id, messages)


def _cleanup_one(session_id: str):
    """清理单个 session 的管理器"""
    _manager_last_activity.pop(session_id, None)
    mgr = _managers.pop(session_id, None)
    if mgr:
        mgr.cancel_all()
    _session_owners.pop(session_id, None)


def session_owner(session_id: str) -> Optional[str]:
    """返回进行中或已持久化会话的用户 ID。"""
    return _session_owners.get(session_id) or _session_db.get_session_owner(session_id)


def check_session_owner(session_id: str, user_id: str) -> None:
    """路由预检无副作用，避免流尚未开始时留下会话占用。"""
    owner = session_owner(session_id)
    if owner is not None and owner != user_id:
        raise PermissionError("会话不属于当前用户")


@asynccontextmanager
async def _session_scope(session_id: str, user_id: str):
    """排队后重新确认归属，在正常返回、异常和断开时统一释放。"""
    async with _get_session_lock(session_id):
        check_session_owner(session_id, user_id)
        _session_owners[session_id] = user_id
        try:
            yield
        finally:
            remove_manager(session_id)


def resolve_pending_answer(session_id: str, questionnaire_id: str, answers: dict) -> bool:
    """兼容仍在等待的旧版问卷。迟到的回答不能重新创建问卷管理器。"""
    manager = _managers.get(session_id)
    return manager is not None and manager.resolve(questionnaire_id, answers)


def _cleanup_expired(now: float):
    """删除所有超过 TTL 未活动的条目"""
    expired = [
        sid for sid, ts in _manager_last_activity.items()
        if now - ts > _TTL_SECONDS and sid not in _session_owners
    ]
    for sid in expired:
        logger.debug(f"QuestionnaireManager TTL expired: {sid}")
        _cleanup_one(sid)


def get_manager(session_id: str) -> QuestionnaireManager:
    """获取或创建会话的问卷管理器（自动 TTL 清理 + LRU 淘汰）"""
    import time
    now = time.time()

    # 1. TTL 过期清理
    _cleanup_expired(now)

    # 2. 已存在则更新活动时间并返回
    if session_id in _managers:
        _manager_last_activity[session_id] = now
        return _managers[session_id]

    # 3. 数量上限控制：LRU 淘汰最久未活动的条目
    if len(_managers) >= _MAX_MANAGERS:
        idle = _manager_last_activity.keys() - _session_owners.keys()
        if idle:
            _cleanup_one(min(idle, key=_manager_last_activity.__getitem__))

    # 4. 创建新管理器
    _managers[session_id] = QuestionnaireManager()
    _manager_last_activity[session_id] = now
    return _managers[session_id]


def remove_manager(session_id: str):
    """清理会话的问卷管理器"""
    _cleanup_one(session_id)


class EventBridge:
    """事件桥接器：拦截 SharedContext 的事件，推送到流"""

    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()

    async def emit(self, event: Event):
        await self.queue.put(event)


async def chat_non_stream(request: ChatRequest) -> ChatResponse:
    """非流式问答（同会话请求排队执行）"""
    from fastapi import HTTPException

    session_id = request.session_id or (
        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"
    )
    try:
        async with _session_scope(session_id, request.user_id or "default"):
            return await _chat_non_stream_locked(request, session_id)
    except ChatContextError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ImageAnalysisError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"请求处理超时（{_REQUEST_TIMEOUT:.0f}s），请稍后重试或简化问题",
        ) from None


async def _use_adaptive_rag() -> bool:
    """只读服务端配置，在接收本轮时固定，不采信客户端 context。"""
    try:
        return await asyncio.to_thread(rag_strategy.get_strategy) == "adaptive"
    except rag_strategy.StrategyUnavailableError:
        logger.warning("无法读取管理员检索策略，本轮沿用经典检索")
        return False


def _resolve_effort(request: ChatRequest) -> ReasoningEffort:
    """低档与自动档共用独立简单问题的快速分流，其他请求分别使用低档和高档。"""
    effort = request.reasoning_effort or DEFAULT_CHAT_EFFORT
    if effort not in ("auto", "low"):
        return effort
    fallback: ReasoningEffort = "high" if effort == "auto" else "low"
    if request.session_id or request.images or request.context:
        return fallback
    if is_plain_chat(request.question) or education_topic(request.question) in QUICK_TOPICS:
        return "none"
    return fallback


def _resolve_chat_effort(request: ChatRequest) -> ReasoningEffort:
    """普通对话与开放分流默认关闭深度推理，仅保留显式中/高/极高档。"""
    effort = request.reasoning_effort or DEFAULT_CHAT_EFFORT
    if effort in ("medium", "high", "xhigh"):
        return effort
    return "none"


def _preload_medical(request: ChatRequest) -> bool:
    """确定是医疗输入时可并行预取。开放问题等分流结果，非医疗问题不查经验。"""
    # 独立科普的经验读取移到检索预取之后，两者并发执行。
    if not request.session_id and not request.context and not request.images and education_topic(request.question):
        return False
    rule = try_rule_classify(request.question)
    context = request.context or {}
    return bool(
        request.images or context.get("task_id") or context.get("safety_flags")
        or context.get("has_images") or (rule and not rule.skip_long_term)
    )


def _read_experiences(request: ChatRequest) -> Dict[str, Any]:
    from mediZJ.evolution import EvolutionService
    return EvolutionService().get_runtime_context(request.user_id or "default", request.question)


async def _prepare_context(request: ChatRequest, session_id: str) -> Dict[str, Any]:
    context = dict(request.context or {})
    # 新会话的 ID 由服务端刚生成，无需回填。续聊已在会话锁内复核用户归属。
    if not request.session_id:
        if _preload_medical(request):
            context.update(await asyncio.to_thread(_read_experiences, request))
        return context
    restore = _restore_short_term(session_id, request.user_id or "default")
    if not _preload_medical(request):
        await restore
        return context
    # 已明确的医疗问题并行读取经验与历史，等两者清理后才释放会话锁。
    experiences, restored = await asyncio.gather(
        asyncio.to_thread(_read_experiences, request), restore, return_exceptions=True,
    )
    if isinstance(experiences, BaseException):
        raise experiences
    if isinstance(restored, BaseException):
        raise restored
    context.update(experiences)
    return context


async def _chat_non_stream_locked(request: ChatRequest, session_id: str) -> ChatResponse:
    """非流式问答（持锁后的实际处理）"""
    adaptive_rag = await _use_adaptive_rag()
    manager = get_manager(session_id)
    trace_id = str(uuid.uuid4())
    runtime_context = await _prepare_context(request, session_id)

    # 图片分析：先用 Vision 模型将图片转为文字描述，再注入上下文
    question = question_with_task(
        request.question, runtime_context, request.user_id or "default"
    )
    if request.images:
        from mediZJ.api.services.image_analyzer import ImageAnalyzer
        runtime_context["has_images"] = True
        question = await ImageAnalyzer().analyze(request.images, question)

    coordinator = SwarmCoordinator(
        questionnaire_manager=manager,
        defer_medical=True,
        reasoning_effort=_resolve_effort(request),
        chat_reasoning_effort=_resolve_chat_effort(request),
        answer_style=request.answer_style,
        review_answers=True,
        adaptive_rag=adaptive_rag,
        experience_reader=None if _preload_medical(request) else lambda: _read_experiences(request),
        user_id=request.user_id
    )
    result = await asyncio.wait_for(
        coordinator.process(**_process_kwargs(
            coordinator,
            question,
            runtime_context,
            session_id,
            trace_id,
        )),
        timeout=_REQUEST_TIMEOUT,
    )
    # 与流式请求一样，长期记忆任务由协调器持有并在停机时回收。
    # 保持非流式原有的 30 秒预算，但不占用会话锁等待提取或远端写入。
    ltm_task = result.pop("_ltm_save_task", None)
    if ltm_task is not None and not ltm_task.done():
        timeout = asyncio.get_running_loop().call_later(30.0, ltm_task.cancel)
        ltm_task.add_done_callback(lambda _: timeout.cancel())

    # 持久化到 SQLite + Milvus（同步驱动，下线程避免阻塞事件循环）
    persist_session_id = result.get("session_id", session_id)
    persisted: Dict[str, Any] = {}
    if persist_session_id:
        try:
            persisted = await asyncio.to_thread(
                _persist_session_turn, persist_session_id, request, result, []
            ) or {}
        except Exception as e:
            logger.warning(f"Failed to persist non-stream session turn: {e}")

    return ChatResponse(
        answer=result.get("answer", ""),
        suggestions=result.get("suggestions", []),
        session_id=result.get("session_id", session_id),
        assistant_message_id=persisted.get("assistant_message_id", ""),
        trace_id=result.get("trace_id", trace_id),
        swarm_enabled=result.get("swarm_enabled", False),
        agents_involved=result.get("agents_involved", []),
        subtasks_completed=result.get("subtasks_completed", 0),
        total_time=result.get("total_time", 0.0),
        swarm_metadata=result.get("swarm_metadata", {}),
        timeout_occurred=result.get("timeout_occurred", False),
        usage=result.get("usage", {}),
        citations=[
            Citation(**c) for c in result.get("citations", [])
        ],
    )


async def chat_stream(
    chat_req: ChatRequest,
    http_request: StarletteRequest,
    *,
    include_internal: bool = False,
) -> AsyncGenerator[str, None]:
    """流式问答（换行分隔 JSON），同会话请求排队执行

    支持客户端断开时自动取消后台处理任务，避免浪费 LLM token。
    """
    session_id = chat_req.session_id or (
        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{str(uuid.uuid4())[:8]}"
    )
    try:
        async with _session_scope(session_id, chat_req.user_id or "default"):
            async with AsyncExitStack() as resources:
                stream = _chat_stream_impl(chat_req, http_request, session_id, resources, include_internal)
                async with aclosing(stream):
                    async for chunk in stream:
                        yield chunk
    except (ImageAnalysisError, ChatContextError) as exc:
        yield _json_line("error", {"error": str(exc)})
    except asyncio.TimeoutError:
        yield _json_line("error", {
            "error": f"请求处理超时（{_REQUEST_TIMEOUT:.0f}s），请稍后重试或简化问题"
        })
    except Exception as exc:
        # 流已启动后无法再切换 HTTP 状态；保证只有一条终止事件。
        logger.error("Chat processing failed: {}", type(exc).__name__)
        yield _json_line("error", {"error": "暂时无法完成咨询，请稍后重试。"})


async def _chat_stream_impl(
    chat_req: ChatRequest,
    http_request: StarletteRequest,
    session_id: str,
    resources: AsyncExitStack,
    include_internal: bool,
) -> AsyncGenerator[str, None]:
    """流式问答（持锁后的实际处理）"""
    import time as _time

    stream_started_at = _time.monotonic()
    adaptive_rag = await _use_adaptive_rag()
    # 澄清问卷挂起期间是用户填写时间，不属于系统延迟，累计后从指标中扣除
    clarify_wait_seconds = 0.0
    first_token_time_ms: Optional[float] = None
    free_chat = False
    _marker_hold = ""  # followups 标记块跨 token 暂存区
    bridge = EventBridge()
    trace_id = str(uuid.uuid4())
    progress = ChatProgress()

    # 1. 发送 start
    start_event = {"session_id": session_id, "trace_id": trace_id}
    yield _json_line("start", start_event if include_internal else {"session_id": session_id})

    # 收集所有事件用于持久化
    collected_events: List[Dict[str, Any]] = [{"event": "start", "data": start_event}]

    warned = urgent_input(chat_req.question)
    if warned:
        warning = {"message": WARNING}
        yield _json_line("immediate_warning", warning)
        collected_events.append({"event": "immediate_warning", "data": warning})

    # 1.5 创建会话的问卷管理器
    manager = get_manager(session_id)

    runtime_context = await _prepare_context(chat_req, session_id)

    # 1.6 注册 Trace 实时推送回调（span 完成时入队 EventBridge）
    trace_collector = None
    if _TRACE_AVAIL:
        collector = TraceCollector()

        def _on_span_complete(span):
            from mediZJ.swarm.events import Event, EventType
            bridge.queue.put_nowait(Event(
                type=EventType.TRACE_SPAN,
                source_agent="trace",
                data={"id": span.id, "trace_id": span.trace_id, "parent_id": span.parent_id,
                      "span_type": span.span_type.value,
                      "name": span.name, "start_time": span.timing.start_time.isoformat(),
                      "duration_ms": span.timing.duration_ms, "status": span.status.value}
            ))

        collector.add_span_callback(trace_id, _on_span_complete)
        resources.callback(collector.remove_span_callback, trace_id, _on_span_complete)

    # 图片分析：先用 Vision 模型将图片转为文字描述，再注入上下文
    question = question_with_task(
        chat_req.question, runtime_context, chat_req.user_id or "default"
    )
    if chat_req.images:
        from mediZJ.api.services.image_analyzer import ImageAnalyzer
        step = {"stage": "image"}
        yield _json_line("thinking_progress", step)
        collected_events.append({"event": "thinking_progress", "data": step})
        runtime_context["has_images"] = True
        question = await ImageAnalyzer().analyze(chat_req.images, question)

    # 2. 创建协调器 + 启动处理
    from mediZJ.api.services.session_runtime import (
        store_runtime, release_runtime, get_answer_queue, clear_answer_queue, expect_answer,
    )

    coordinator = SwarmCoordinator(
        event_callback=lambda event: bridge.queue.put_nowait(event),
        questionnaire_manager=manager,
        defer_medical=True,
        reasoning_effort=_resolve_effort(chat_req),
        chat_reasoning_effort=_resolve_chat_effort(chat_req),
        answer_style=chat_req.answer_style,
        review_answers=True,
        adaptive_rag=adaptive_rag,
        experience_reader=None if _preload_medical(chat_req) else lambda: _read_experiences(chat_req),
        user_id=chat_req.user_id
    )
    if _TRACE_AVAIL:
        trace_collector = coordinator._init_trace(trace_id)

    trace_finished = False

    async def _finish_trace(trace_result: Optional[Dict[str, Any]] = None):
        nonlocal trace_finished
        if trace_finished or trace_collector is None:
            return
        trace_finished = True
        payload = trace_result or {}
        await coordinator._flush_trace(
            trace_collector,
            trace_id,
            session_id,
            question,
            payload.get("mode", "error"),
            payload,
            runtime_context,
        )

    resources.push_async_callback(_finish_trace)

    # 流式路径启用 HITL：构建带 checkpointer 的图，供 clarify interrupt 挂起/恢复
    start_time = datetime.now()
    runtime = SessionRuntime.create(
        coordinator, question, runtime_context, session_id, start_time,
        event_callback=bridge.queue.put_nowait,
    )
    store_runtime(runtime)

    resources.callback(release_runtime, session_id)
    answer_queue = get_answer_queue(session_id)
    resources.callback(clear_answer_queue, session_id)

    async def _run_pipeline(resume: Any = None):
        """执行图：正常执行返回结果；clarify interrupt 挂起返回 {"_interrupted": True}。

        超时仅包裹图执行阶段：interrupt 挂起时任务已返回，等待用户答案期间
        无活跃超时（用户不回答则一直等待）。
        """
        return await asyncio.wait_for(
            runtime.advance(resume),
            timeout=_REQUEST_TIMEOUT,
        )

    process_task = asyncio.create_task(_run_pipeline())

    # 2.5 启动客户端断开检测任务
    async def _wait_for_disconnect():
        """等待客户端断开连接"""
        while True:
            if await http_request.is_disconnected():
                return
            await asyncio.sleep(0.1)

    disconnect_task = asyncio.create_task(_wait_for_disconnect())

    async def _stop_children() -> None:
        # 同时覆盖 ASGI 取消、生成器 aclose、图异常和客户端主动断开。
        for task in (process_task, disconnect_task):
            task.cancel()
        await asyncio.gather(process_task, disconnect_task, return_exceptions=True)

    resources.push_async_callback(_stop_children)

    # 3. 持续从队列读取事件并发送（同时监控断开和完成）
    #
    # thinking 批量缓冲：避免每个 reasoning token 都生成一条 SSE 事件，
    # 改为按 agent+iteration 聚合，每隔 THINK_FLUSH_INTERVAL 秒或缓冲区
    # 达到阈值时批量发送，大幅减少事件数量和网络往返。
    THINK_FLUSH_INTERVAL = 0.08      # 80ms 批量间隔
    THINK_FLUSH_MIN_CHARS = 20       # 累积至少 20 字符再发送（避免首字符延迟感）
    # phase 必须纳入 key 并原样保留，否则 LeadAgent 第 2 轮澄清会被
    # 前端的旧版 iteration=2 兼容逻辑误判为“结果汇总”。
    _think_buf: Dict[str, Dict[str, Any]] = {}
    _last_think_flush = _time.monotonic()

    def _flush_think_buffer(force: bool = False):
        """将缓冲的 thinking token 合并为批量事件并 yield 到外层 generator"""
        nonlocal _last_think_flush
        now = _time.monotonic()
        for key, entry in list(_think_buf.items()):
            text = entry["content"]
            if not text:
                del _think_buf[key]
                continue
            # 非强制刷新时：间隔未到且字符数不足则跳过
            if not force and now - _last_think_flush < THINK_FLUSH_INTERVAL and len(text) < THINK_FLUSH_MIN_CHARS:
                continue
            # 合并为一个批量 thinking 事件
            batch_dict = {
                "source_agent": entry["agent"],
                "data": {
                    "content": text,
                    "iteration": entry["iteration"],
                    **entry["metadata"],
                },
                "timestamp": datetime.now().isoformat(),
            }
            # 使用闭包捕获当前值（非局部变量引用在 generator 中安全）
            _yield_event("agent_thinking", batch_dict)
            del _think_buf[key]
        if force or not _think_buf:
            _last_think_flush = now

    # 收集 _yield_event 闭包捕获的待发送事件列表
    _pending_yields: List[tuple] = []

    def _elapsed_ms() -> float:
        """扣除问卷等待后的净耗时（毫秒）"""
        return max(
            0.0,
            _time.monotonic() - stream_started_at - clarify_wait_seconds,
        ) * 1000

    def _yield_event(evt_name: str, evt_data: Dict[str, Any]):
        """将事件加入待发送列表（在 _drain_one 中统一 yield）"""
        _pending_yields.append((evt_name, evt_data))

    def _drain_one(event: Event):
        """处理单个事件：映射类型 → 加入待发送列表或缓冲"""
        nonlocal first_token_time_ms, _marker_hold, free_chat
        mapped_type = _map_event_type(event.type.value)
        if mapped_type == "intent_classified":
            free_chat = event.data.get("intent") == "others"

        # 仅透传最终回答 token。Swarm Worker 的中间产物不得进入正文。
        if mapped_type == "agent_content_delta":
            if event.data.get("is_final"):
                token = event.data.get("token") or ""
                # 过滤 followups 标记块，避免注释文本出现在正文
                if not free_chat:  # 普通编程回答中的 HTML 注释属于有效代码
                    token, _marker_hold = split_marker_stream(_marker_hold + token)
                if not token:
                    return
                if _think_buf:
                    _flush_think_buffer(force=True)
                if first_token_time_ms is None and token.strip():
                    first_token_time_ms = _elapsed_ms()
                evt_dict = event.to_dict()
                evt_dict["data"]["token"] = token
                _yield_event(mapped_type, evt_dict)
            return

        # thinking 事件进入批量缓冲
        if mapped_type == "agent_thinking":
            d = event.data
            agent = event.source_agent
            if not include_internal:
                # 普通用户只需要阶段，原始推理不进入缓冲、持久化或响应。
                _yield_event(mapped_type, {
                    "source_agent": agent,
                    "data": {key: d[key] for key in ("phase", "iteration", "status", "topic") if key in d},
                })
                return
            iteration = d.get("iteration", 0)
            phase = d.get("phase", "")
            key = f"{agent}:{phase}:{iteration}"
            if key not in _think_buf:
                _think_buf[key] = {
                    "content": "",
                    "agent": agent,
                    "iteration": iteration,
                    "metadata": {},
                }
            _think_buf[key]["content"] += d.get("content", "")
            _think_buf[key]["metadata"].update({
                field: d[field]
                for field in ("phase", "title", "status", "topic")
                if field in d
            })
            # 达到阈值或 thinking_done 后强制刷新
            total_chars = len(_think_buf[key]["content"])
            if total_chars >= THINK_FLUSH_MIN_CHARS or _time.monotonic() - _last_think_flush >= THINK_FLUSH_INTERVAL:
                _flush_think_buffer(force=False)
            return

        # 非 thinking 事件到达时，先刷新 thinking 缓冲（保证时序）
        _flush_think_buffer(force=True)

        if mapped_type == "agent_questionnaire":
            expect_answer(session_id, event.data.get("questionnaire_id", ""))
            _yield_event("agent_questionnaire", event.to_dict())
            return

        _yield_event(mapped_type, event.to_dict())

    def _emit_pending() -> List[str]:
        lines = []
        for name, data in _pending_yields:
            # 从真实节点生成有限的公开摘要。原始推理、参数和中间回答仅供管理端。
            if name not in PUBLIC_EVENTS:
                step = progress.observe(name, data)
                if step:
                    lines.append(_json_line("thinking_progress", step))
                    collected_events.append({"event": "thinking_progress", "data": step})
                if not include_internal or name == "thinking_progress":
                    continue
            if not include_internal:
                if name == "agent_content_delta":
                    data = {"data": {"token": data["data"]["token"], "is_final": True}}
                elif name in {"agent_questionnaire", "agent_questionnaire_cancelled"}:
                    data = {"data": {key: value for key, value in data["data"].items()
                                     if key in {"questionnaire_id", "questionnaire_data"}}}
                else:
                    data = {key: value for key, value in data.items()
                            if key not in {"source_agent", "trace_id", "target_agent"}}
            lines.append(_json_line(name, data))
            if name != "agent_content_delta":
                collected_events.append({"event": name, "data": data})
        _pending_yields.clear()
        return lines

    # 图结束和队列收到事件可能发生在同一轮调度中。先消费已取出的
    # 事件，再排空剩余队列，最后才判断是否需要挂起等待用户作答。
    while True:
        while not process_task.done():
            get_event = asyncio.create_task(bridge.queue.get())
            try:
                ready, _ = await asyncio.wait(
                    [get_event, process_task, disconnect_task],
                    timeout=(
                        max(0.0, _last_think_flush + THINK_FLUSH_INTERVAL - _time.monotonic())
                        if _think_buf else None
                    ),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disconnect_task in ready:
                    return
                if get_event in ready:
                    _drain_one(get_event.result())
            finally:
                if not get_event.done():
                    get_event.cancel()
                    await asyncio.gather(get_event, return_exceptions=True)
            if not ready:
                _flush_think_buffer(force=True)
            for line in _emit_pending():
                yield line

        if disconnect_task.done():
            return
        while not bridge.queue.empty():
            _drain_one(bridge.queue.get_nowait())
        _flush_think_buffer(force=True)
        for line in _emit_pending():
            yield line

        result = process_task.result()
        if not isinstance(result, dict) or not result.get("_interrupted"):
            break

        wait_started = _time.monotonic()
        answer_task = asyncio.create_task(answer_queue.get())
        try:
            ready, _ = await asyncio.wait(
                [answer_task, disconnect_task], return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in ready:
                return
            answers = answer_task.result()
        finally:
            if not answer_task.done():
                answer_task.cancel()
                await asyncio.gather(answer_task, return_exceptions=True)
        clarify_wait_seconds += _time.monotonic() - wait_started
        if not warned and urgent_answers(answers):
            warned = True
            warning = {"message": WARNING}
            yield _json_line("immediate_warning", warning)
            collected_events.append({"event": "immediate_warning", "data": warning})
        process_task = asyncio.create_task(_run_pipeline(resume=answers))

    clear_answer_queue(session_id)
    disconnect_task.cancel()

    # 组装对外 result（含 LTM fire-and-forget，与 coordinator.process() 一致）
    result = coordinator.compose_result(
        question, result, start_time, session_id, trace_id=trace_id,
        excluded_wait_seconds=clarify_wait_seconds,
    )
    if first_token_time_ms is None and result.get("answer"):
        first_token_time_ms = _elapsed_ms()
    result["first_token_time_ms"] = first_token_time_ms
    await _finish_trace(result)

    # 6. 发送建议
    suggestions = result.get("suggestions", [])
    if suggestions:
        suggestions_payload = {"suggestions": suggestions}
        yield _json_line("suggestions", suggestions_payload)
        collected_events.append({"event": "suggestions", "data": suggestions_payload})

    # 6.5 持久化到 SQLite + Milvus（在 done 之前，确保前端 loadSessions 能查到）
    # 同步驱动，下线程避免阻塞事件循环
    persisted: Dict[str, Any] = {}
    try:
        persisted = await asyncio.to_thread(
            _persist_session_turn, session_id, chat_req, result, collected_events
        ) or {}
    except Exception as e:
        logger.warning(f"Failed to persist session turn: {e}")

    # 7. 发送 done（最后一个事件）
    done_data = {
        "session_id": result.get("session_id", session_id),
        "assistant_message_id": persisted.get("assistant_message_id", ""),
        "trace_id": result.get("trace_id", trace_id),
        "total_time": result.get("total_time", 0.0),
        "time_to_first_token": (
            result["first_token_time_ms"] / 1000
            if result.get("first_token_time_ms") is not None
            else None
        ),
        "swarm_metadata": result.get("swarm_metadata", {}),
        "swarm_enabled": result.get("swarm_enabled", False),
        "agents_involved": result.get("agents_involved", []),
        "answer": result.get("answer", ""),
        "usage": result.get("usage", {}),
        "performance_metrics": result.get("performance_metrics", {}),
        "citations": result.get("citations", []),
    }
    # 客户端可能收到 done 就关闭连接，先保存回放。长期记忆由服务统一收尾，
    # 不在这里等待模型评估，避免继续占用会话锁。
    collected_events.append({"event": "done", "data": done_data})
    try:
        await asyncio.to_thread(_save_session_events, session_id, collected_events, result)
    except Exception as exc:
        logger.warning("Failed to save session events ({})", type(exc).__name__)
    if not include_internal:
        done_data = {key: done_data[key] for key in (
            "session_id", "assistant_message_id", "total_time", "time_to_first_token",
            "answer", "citations",
        )}
    yield _json_line("done", done_data)


def _merge_thinking_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """合并流式 thinking token，同时保留实时事件的完整结构。"""
    merged: List[Dict[str, Any]] = []
    buf_agent: Optional[str] = None
    buf_iteration: Optional[int] = None
    buf_phase: Optional[str] = None
    buf_parts: List[str] = []
    buf_envelope: Optional[Dict[str, Any]] = None
    buf_payload: Optional[Dict[str, Any]] = None

    def _flush():
        """将缓冲区中的 token 拼接为一条完整事件"""
        if not buf_parts or buf_envelope is None or buf_payload is None:
            return
        envelope = dict(buf_envelope)
        payload = dict(buf_payload)
        payload["content"] = "".join(buf_parts)
        envelope["data"] = payload
        merged.append({
            "event": "agent_thinking",
            "data": envelope,
        })

    for ev in events:
        if ev.get("event") != "agent_thinking":
            _flush()
            buf_parts.clear()
            buf_agent = buf_iteration = buf_phase = None
            buf_envelope = buf_payload = None
            merged.append(ev)
            continue

        data = ev.get("data", {})
        agent = data.get("source_agent")
        payload = data.get("data", data)
        iteration = payload.get("iteration")
        phase = payload.get("phase")

        if buf_payload is not None and (agent, iteration, phase) == (buf_agent, buf_iteration, buf_phase):
            # 同一轮 thinking，追加 token
            buf_parts.append(payload.get("content", ""))
            buf_payload.update({
                key: value for key, value in payload.items() if key != "content"
            })
        else:
            # 新的一轮 thinking，先 flush 旧的
            _flush()
            buf_agent = agent
            buf_iteration = iteration
            buf_phase = phase
            buf_parts = [payload.get("content", "")]
            buf_envelope = dict(data)
            buf_payload = dict(payload)

    _flush()
    return merged


def _save_session_events(session_id: str, events: List[Dict[str, Any]], result: Dict[str, Any]):
    """将 SSE 事件列表持久化为 JSON 文件，供历史回放使用"""
    _SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    filepath = _SUMMARY_DIR / f"session_{session_id}.json"
    # 过滤掉流式内容增量事件（历史回放不需要）
    _SKIP_TYPES = {"agent_content_delta"}
    filtered = [e for e in events if e.get("event") not in _SKIP_TYPES]
    # 合并流式 thinking token 为完整文本
    filtered = _merge_thinking_events(filtered)
    payload = {
        "session_id": session_id,
        "events": filtered,
        "suggestions": result.get("suggestions", []),
        "answer": result.get("answer", ""),
        "agents_involved": result.get("agents_involved", []),
        "subtasks_completed": result.get("subtasks_completed", 0),
        "total_time": result.get("total_time", 0.0),
        "swarm_enabled": result.get("swarm_enabled", False),
        "usage": result.get("usage", {}),
        "performance_metrics": result.get("performance_metrics", {}),
        "citations": result.get("citations", []),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"Saved session events: {filepath}")


def _json_line(event_name: str, data: Dict[str, Any]) -> str:
    """单行 JSON，格式：{"event": "xxx", "data": {...}}\n"""
    return json.dumps(
        {"event": event_name, "data": data},
        ensure_ascii=False,
        default=str
    ) + "\n"


def _map_event_type(event_type: str) -> str:
    """映射内部事件类型到流事件名"""
    mapping = {
        "swarm_started": "agent_start",
        "task_decomposed": "task_decomposed",
        "subtask_started": "agent_start",
        "subtask_completed": "agent_complete",
        "context_updated": "agent_tool_result",
        "agent_question": "agent_tool_call",
        "agent_answer": "agent_tool_result",
        "swarm_completed": "agent_complete",
        "trace_span": "trace_span",
    }
    return mapping.get(event_type, event_type)


def _persist_session_turn(
    session_id: str,
    request: ChatRequest,
    result: Dict[str, Any],
    collected_events: List[Dict[str, Any]],
):
    """将本轮对话持久化到 SQLite，并索引到 Milvus"""
    now = datetime.now().isoformat()
    turn_index = _session_db.get_turn_count(session_id)

    # 过滤掉流式内容增量事件（与 _save_session_events 一致）
    _SKIP_TYPES = {"agent_content_delta"}
    filtered_events = [
        e for e in collected_events if e.get("event") not in _SKIP_TYPES
    ]
    filtered_events = _merge_thinking_events(filtered_events)

    saved = _session_db.save_turn(
        session_id=session_id,
        turn_index=turn_index,
        user_msg={
            "role": "user",
            "content": request.question,
            "timestamp": now,
            "images": request.images or [],
        },
        assistant_msg={
            "role": "assistant",
            "content": result.get("answer", ""),
            "timestamp": now,
            "agent_events": filtered_events,
            "suggestions": result.get("suggestions", []),
            "agents_involved": result.get("agents_involved", []),
            "total_time": result.get("total_time", 0.0),
            "total_tokens": result.get("usage", {}).get("total_tokens", 0),
            "subtasks_completed": result.get("subtasks_completed", 0),
            "mode": "swarm" if result.get("swarm_enabled", False) else "single",
            "parallel_efficiency": result.get("performance_metrics", {}).get("parallel_efficiency", 0),
            "information_coverage": result.get("performance_metrics", {}).get("information_coverage", 0),
            "redundancy": result.get("performance_metrics", {}).get("redundancy", 0),
            "citations": result.get("citations", []),
            "trace_id": result.get("trace_id", ""),
            "time_to_first_token": (
                result["first_token_time_ms"] / 1000
                if result.get("first_token_time_ms") is not None
                else None
            ),
        },
        user_id=request.user_id or "default",
    )

    # 通用对话保留 SQLite 回放与本会话短期历史，不进入医疗经验评估或病例向量库。
    if result.get("intent") == "others":
        return saved

    try:
        from mediZJ.evolution import EvolutionService

        evolution = EvolutionService()
        assistant_message_id = int(saved["assistant_message_id"])
        evolution.storage.record_exposures(
            assistant_message_id,
            request.user_id or "default",
            result.get("experience_assignments", []),
        )
        evolution.maybe_enqueue_sample(
            assistant_message_id,
            request.user_id or "default",
        )
    except Exception as exc:
        logger.warning(f"Failed to enqueue evolution evaluation: {exc}")

    # 索引到 Milvus（每次更新摘要，用于语义搜索）
    try:
        session_data = _session_db.get_index_metadata(
            session_id,
            request.user_id or "default",
        )
        if session_data:
            first_q = (session_data.get("first_question") or "")[:100]
            turn_count = session_data.get("turn_count", 0)
            summary = (
                f"会话共 {turn_count} 轮。首问：{first_q}"
            )
            _get_session_vectors().index_session(
                session_id=session_id,
                summary_text=summary,
                user_id=request.user_id or "default",
                mode=session_data.get("mode", "single"),
                created_at=session_data.get("created_at", ""),
                total_tokens=session_data.get("total_tokens", 0),
            )
    except Exception as e:
        logger.warning(f"Failed to index session to Milvus: {e}")

    return saved
