"""
长期记忆：基于 Mem0 的跨会话记忆管理

功能：
- 使用 Mem0 API 存储会话总结
- 向量相似度搜索历史会话
- 支持多用户和多 Agent

Mem0 优势：
- 自动向量化和相似度搜索
- 云端或本地 Qdrant 存储
- 内置去重和摘要
"""
from __future__ import annotations

import asyncio
import os
import threading
import weakref
from collections import OrderedDict
from contextvars import Context
from datetime import datetime
from typing import Any, Dict, List, Optional

from loguru import logger

# Harness Engineering: 熵管理
try:
    from .entropy_manager import MemoryEntropyManager
    from .embedding import load_embedding_model
    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without entropy management")
    ENTROPY_ENABLED = False

try:
    from mem0 import MemoryClient  # type: ignore[import-untyped]
    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False
    logger.warning("mem0ai not installed. Long-term memory disabled. Install with: pip install mem0ai")


# SDK 0.1.0 每次构造都同步请求验证凭据。仅共享初始化结果，不缓存查询或回答。
# HTTPX 连接池可跨线程使用，但会保留 Cookie，所以同时按用户和凭据隔离。
_CLIENT_LIMIT = 16
_clients: OrderedDict[tuple[asyncio.AbstractEventLoop, str, str], asyncio.Future[MemoryClient]] = OrderedDict()
_clients_lock = threading.Lock()


def clear_mem0_clients() -> None:
    """退出时释放缓存引用，在途同步操作完成后再由终结器关闭连接。"""
    with _clients_lock:
        _clients.clear()


def _connect(api_key: str) -> MemoryClient:
    client = MemoryClient(api_key=api_key)
    transport = getattr(client, "client", None)
    if transport is not None:
        weakref.finalize(client, transport.close)
    return client


async def _shared_client(user_id: str, api_key: str) -> MemoryClient:
    loop = asyncio.get_running_loop()
    key = (loop, user_id, api_key)

    def failed(done: asyncio.Future[MemoryClient]) -> bool:
        return done.cancelled() or done.exception() is not None

    def discard_failure(done: asyncio.Future[MemoryClient]) -> None:
        if failed(done):
            with _clients_lock:
                if _clients.get(key) is done:
                    del _clients[key]

    # 不在锁内等待网络，也不让同一用户的并发请求各占一个线程等待初始化。
    with _clients_lock:
        pending = _clients.get(key)
        # 初始化可能在注册回调前就已失败，此时下一次请求不必等回调调度。
        if pending is None or (pending.done() and failed(pending)):
            pending = loop.run_in_executor(None, _connect, api_key)
            pending.add_done_callback(discard_failure, context=Context())
            _clients[key] = pending
            if len(_clients) > _CLIENT_LIMIT:
                _clients.popitem(last=False)
        else:
            _clients.move_to_end(key)
    # 单次搜索超时或断连不能取消其他读写依赖的同一次凭据验证。
    return await asyncio.shield(pending)


class LongTermMemory:
    """
    长期记忆管理器（基于 Mem0）

    功能：
    1. 存储会话总结到 Mem0
    2. 搜索相似历史会话（向量相似度）

    使用场景：
    - 会话结束后保存总结
    - 会话开始前检索相似案例
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        user_id: str = "default",
    ):
        """
        初始化长期记忆管理器

        Args:
            config: Mem0 配置字典，包含 api_key 等配置
        """
        self.user_id = user_id
        self._key: str = (config or {}).get("api_key", os.getenv("MEM0_API_KEY")) or ""
        self.enabled = bool(MEM0_AVAILABLE and self._key)

    async def _request(self, operation: str, **kwargs: Any) -> Any:
        # 只共享凭据验证。若当前调用已经超时，不再触发后续查询或写入。
        client = await _shared_client(self.user_id, self._key)
        return await asyncio.to_thread(getattr(client, operation), **kwargs)

    async def add_session_summary(
        self,
        session_id: str,
        question: str,
        answer: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        添加会话总结到 Mem0（异步，5秒超时）

        Args:
            session_id: 会话ID
            question: 用户问题
            answer: 系统回答
            metadata: 额外元数据（复杂度、时间等）

        Returns:
            记忆ID，失败返回 None
        """
        if not self.enabled:
            return None

        try:
            # 构建记忆文本（包含问题和答案摘要）
            memory_text = f"问题：{question}\\n回答：{answer[:500]}..."

            # 异步添加到 Mem0（5秒超时）
            result = await asyncio.wait_for(
                self._request(
                    "add",
                    messages=[{"role": "user", "content": memory_text}],
                    user_id=f"mediZJ_user_{self.user_id}",
                    metadata={
                        "type": "session_summary",
                        "session_id": session_id,
                        "timestamp": datetime.now().isoformat(),
                        **(metadata or {})
                    }
                ),
                timeout=5.0
            )

            # SDK 可能返回顶层 id、空结果，或 results 中的新增记录。
            if isinstance(result, dict) and result.get("id"):
                return str(result["id"])
            entries = result.get("results") if isinstance(result, dict) else result
            if isinstance(entries, list):
                return next(
                    (str(item["id"]) for item in entries if isinstance(item, dict) and item.get("id")),
                    None,
                )
            return result if isinstance(result, str) and result.strip() else None

        except asyncio.TimeoutError:
            logger.warning("Mem0 add timeout (5s), completion unknown")
            return None
        except Exception as e:
            logger.error("Mem0 add failed ({})", type(e).__name__)
            return None

    async def search_similar_sessions(
        self,
        query: str,
        limit: int = 5,
        *,
        timeout_seconds: float | None = None,
    ) -> List[Dict[str, Any]]:
        """查询相似会话。指定预算时包含初始化、检索和去重，默认仅限制网络等待。"""
        if not self.enabled or limit <= 0 or (timeout_seconds is not None and timeout_seconds <= 0):
            return []

        async def search() -> List[Dict[str, Any]]:
            request = self._request(
                "search", query=query, user_id=f"mediZJ_user_{self.user_id}", limit=limit * 2,
            )
            if timeout_seconds is None:
                results = await asyncio.wait_for(request, timeout=5.0)
            else:
                results = await request
            entries = results.get("results") if isinstance(results, dict) else results
            if not isinstance(entries, list) or not entries:
                return []
            return await asyncio.to_thread(self._format_results, entries, limit)

        try:
            return await asyncio.wait_for(search(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            logger.warning("Mem0 search timeout ({}s), continuing without long-term memory", timeout_seconds or 5.0)
            return []
        except Exception as e:
            logger.error("Mem0 search failed ({})", type(e).__name__)
            return []

    def _format_results(self, entries: list[Any], limit: int) -> List[Dict[str, Any]]:
        formatted_results = []
        for result in entries:
            if not isinstance(result, dict):
                continue
            if result.get("user_id") not in (None, f"mediZJ_user_{self.user_id}"):
                continue
            metadata = result.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            formatted_results.append({
                "memory_id": result.get("id", "unknown"),
                "content": result.get("memory", result.get("text", "")),
                "score": result.get("score", 0.0),
                "metadata": metadata,
                "timestamp": metadata.get("timestamp"),
            })

        # 没有命中时不加载编码器。首次加载和向量编码都在工作线程及预算内。
        if ENTROPY_ENABLED and formatted_results:
            manager = MemoryEntropyManager(embedding_client=load_embedding_model())
            formatted_results = manager.deduplicate_sessions(formatted_results)
        return formatted_results[:limit]
