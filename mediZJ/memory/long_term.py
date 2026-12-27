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
import asyncio
import threading
import weakref
from typing import Dict, List, Any, Optional
from datetime import datetime
from loguru import logger
import os

# Harness Engineering: 熵管理
try:
    from .entropy_manager import MemoryEntropyManager
    from .embedding import load_embedding_model
    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without entropy management")
    ENTROPY_ENABLED = False

try:
    from mem0 import MemoryClient
    MEM0_AVAILABLE = True
except ImportError:
    MEM0_AVAILABLE = False
    logger.warning("mem0ai not installed. Long-term memory disabled. Install with: pip install mem0ai")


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
        self._key = (config or {}).get("api_key", os.getenv("MEM0_API_KEY"))
        self.enabled = bool(MEM0_AVAILABLE and self._key)
        self._init_lock = threading.Lock()
        self.mem0: Optional[MemoryClient] = None
        self.entropy_manager: Optional["MemoryEntropyManager"] = None
        if self.enabled and ENTROPY_ENABLED:
            self.entropy_manager = MemoryEntropyManager(embedding_client=load_embedding_model())

    def _get_client(self) -> "MemoryClient":
        # SDK 构造时同步访问网络验证凭据，只在首次实际使用时由工作线程初始化。
        with self._init_lock:
            if self.mem0 is None:
                client = MemoryClient(api_key=self._key)
                # 当前 SDK 没有 close，最后一次进行中的同步调用结束后再归还连接。
                transport = getattr(client, "client", None)
                if transport is not None:
                    weakref.finalize(client, transport.close)
                self.mem0 = client
            return self.mem0

    async def _request(self, operation: str, **kwargs: Any) -> Any:
        # 初始化与实际调用共享外层超时。若初始化已超时，不再启动后续写入。
        client = await asyncio.to_thread(self._get_client)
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
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        搜索相似的历史会话（异步，5秒超时，向量相似度搜索，自动去重）

        Args:
            query: 查询文本（通常是用户问题）
            limit: 返回结果数量

        Returns:
            相似会话列表，每个包含 memory_id、content、score、metadata
        """
        if not self.enabled or limit <= 0:
            return []

        try:
            # 异步搜索 Mem0（5秒超时）
            results = await asyncio.wait_for(
                self._request(
                    "search",
                    query=query,
                    user_id=f"mediZJ_user_{self.user_id}",
                    limit=limit * 2
                ),
                timeout=5.0
            )

            formatted_results = []
            results_list = results.get("results", []) if isinstance(results, dict) else results
            if not isinstance(results_list, list):
                return []

            for result in results_list:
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
                    "timestamp": metadata.get("timestamp")
                })

            # Harness Engineering: 熵管理 - 去重相似会话（encode 下线程）
            if self.entropy_manager and len(formatted_results) > 0:
                formatted_results = await asyncio.to_thread(
                    self.entropy_manager.deduplicate_sessions, formatted_results
                )

            # 限制返回数量
            formatted_results = formatted_results[:limit]

            logger.debug("Found {} similar sessions", len(formatted_results))
            return formatted_results

        except asyncio.TimeoutError:
            logger.warning("Mem0 search timeout (5s), continuing without long-term memory")
            return []
        except Exception as e:
            logger.error("Mem0 search failed ({})", type(e).__name__)
            return []


