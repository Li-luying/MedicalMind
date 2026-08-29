"""
短期记忆：会话级对话历史管理

功能：
- 管理会话级的对话历史（messages）
- 支持两种存储后端：内存和 Redis（由 SHORT_TERM_MEMORY_STORAGE 控制）
- 自动过期机制（默认 1 小时，可配置）
- 熵管理：自动去重和压缩（Harness Engineering）

Redis 后端数据模型（分离存储）：
- wm:{session_id}      → List    LPUSH 工作记忆（JSON 消息，最新在前）
- summary:{session_id} → String  压缩会话摘要（增量追加，行分隔 JSON 消息）
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import asyncio
import json
import os
import time
from loguru import logger

# Harness Engineering: 熵管理
try:
    from .entropy_manager import MemoryEntropyManager
    from .embedding import load_embedding_model

    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without entropy management")
    ENTROPY_ENABLED = False

# Redis 压缩 Lua 脚本：原子地追加摘要 + 裁剪 List
_COMPRESS_LUA = """
local wm_key = KEYS[1]
local summary_key = KEYS[2]
local keep_recent = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local new_summaries_json = ARGV[3]

local wm_len = redis.call('LLEN', wm_key)
if wm_len <= keep_recent + 1 then
    return {err = 'not_enough_messages'}
end

-- 读取旧摘要（可能为空）
local old_summaries = redis.call('GET', summary_key) or ''

-- 拼接新摘要
local new_summaries
if old_summaries == '' then
    new_summaries = new_summaries_json
else
    new_summaries = old_summaries .. '\\n' .. new_summaries_json
end

-- 写入摘要并设置 TTL
redis.call('SETEX', summary_key, ttl, new_summaries)

-- 裁剪工作记忆，只保留最近 keep_recent 条
redis.call('LTRIM', wm_key, 0, keep_recent - 1)
redis.call('EXPIRE', wm_key, ttl)

return {ok = 'compressed'}
"""


@dataclass
class ConversationHistory:
    """对话历史数据类（memory 模式使用；Redis 模式通过 _load_from_redis 构建）"""
    session_id: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_updated: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    _uncompressed_start: int = 0  # 未压缩消息在 messages 中的起始索引

    def add_message(self, role: str, content: str):
        """添加消息"""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        self.last_updated = datetime.now()

    def get_recent_messages(self, limit: Optional[int] = 50) -> List[Dict[str, str]]:
        """获取最近的消息（limit 为 None 时返回全部）"""
        if limit is None:
            return list(self.messages)
        return self.messages[-limit:]

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "session_id": self.session_id,
            "messages": self.messages,
            "created_at": self.created_at.isoformat(),
            "last_updated": self.last_updated.isoformat(),
            "metadata": self.metadata,
            "_uncompressed_start": self._uncompressed_start
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConversationHistory":
        """从字典创建"""
        return cls(
            session_id=data["session_id"],
            messages=data["messages"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_updated=datetime.fromisoformat(data["last_updated"]),
            metadata=data.get("metadata", {}),
            _uncompressed_start=data.get("_uncompressed_start", len(data["messages"]))
        )


class ShortTermMemory:
    """
    短期记忆管理器（单例模式）

    支持两种存储后端：
    1. memory：纯内存存储（快速但不持久）
    2. redis：Redis 存储（持久，需要 Redis 服务）

    Redis 模式数据模型（分离存储）：
    - wm:{session_id}: List，LPUSH 工作记忆消息
    - summary:{session_id}: String，压缩摘要增量追加

    使用场景：
    - 管理单次会话的对话历史
    - Agent Loop 中的消息记录
    - 会话结束后转换为长期记忆
    """

    _instance = None  # 单例实例

    def __new__(cls, *args, **kwargs):
        """单例模式：确保只有一个 ShortTermMemory 实例"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(
            self,
            storage_type: Optional[str] = None,
            redis_config: Optional[Dict[str, Any]] = None,
            llm_client=None,
            ttl_seconds: Optional[int] = None
    ):
        """初始化短期记忆管理器"""
        # 防止重复初始化
        if hasattr(self, '_initialized'):
            return

        configured_storage = storage_type or os.getenv(
            "SHORT_TERM_MEMORY_STORAGE", "memory"
        )
        self.storage_type = configured_storage.strip().lower()
        if self.storage_type not in {"memory", "redis"}:
            raise ValueError(
                "SHORT_TERM_MEMORY_STORAGE must be 'memory' or 'redis'"
            )

        if ttl_seconds is None:
            ttl_seconds = self._env_int("SHORT_TERM_MEMORY_TTL", 3600)
        if ttl_seconds <= 0:
            raise ValueError("SHORT_TERM_MEMORY_TTL must be greater than 0")
        self.ttl_seconds = ttl_seconds
        self.sessions: Dict[str, ConversationHistory] = {}
        # per-session 写锁：防止同会话并发 add_message 与增量压缩交错导致消息丢失
        self._session_locks: Dict[str, asyncio.Lock] = {}
        # per-session 压缩防重入标志：避免同一会话的多个压缩任务并发执行
        self._compressing: Dict[str, bool] = {}
        # 全量过期清理的节流时间戳（monotonic），避免每次写入都 O(n) 全扫
        self._last_evict_at: float = 0.0
        self.redis_client = None
        self._compress_script = None  # Redis Lua 脚本（惰性注册）
        self._initialized = True

        # Harness Engineering: 熵管理器
        if ENTROPY_ENABLED:
            embedding_client = load_embedding_model()
            self.entropy_manager = MemoryEntropyManager(
                embedding_client=embedding_client, llm_client=llm_client
            )
            logger.debug("✅ Entropy management enabled for short-term memory")
        else:
            self.entropy_manager = None

        if self.storage_type == "redis":
            try:
                import redis
                config = redis_config or self._redis_config_from_env()
                self.redis_client = redis.Redis(
                    host=config.get("host", "localhost"),
                    port=config.get("port", 6379),
                    db=config.get("db", 0),
                    password=config.get("password"),
                    decode_responses=True
                )
                # 测试连接
                self.redis_client.ping()
                # 注册 Lua 压缩脚本
                self._compress_script = self.redis_client.register_script(_COMPRESS_LUA)
                logger.info(
                    "ShortTermMemory initialized with Redis "
                    f"({config.get('host', 'localhost')}:{config.get('port', 6379)} "
                    f"db={config.get('db', 0)})"
                )
            except Exception as e:
                logger.error(f"Failed to connect to Redis: {e}. Falling back to memory storage.")
                self.storage_type = "memory"
                self.redis_client = None
        else:
            logger.info("ShortTermMemory initialized with in-memory storage")

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        """Read an integer environment variable with a useful error message."""
        raw_value = os.getenv(name, str(default))
        try:
            return int(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc

    @classmethod
    def _redis_config_from_env(cls) -> Dict[str, Any]:
        """Build Redis connection settings from the process environment."""
        return {
            "host": os.getenv("REDIS_HOST", "localhost"),
            "port": cls._env_int("REDIS_PORT", 6379),
            "db": cls._env_int("REDIS_DB", 0),
            "password": os.getenv("REDIS_PASSWORD") or None,
        }

    # ===== Redis key helpers =====

    @staticmethod
    def _wm_key(session_id: str) -> str:
        return f"wm:{session_id}"

    @staticmethod
    def _summary_key(session_id: str) -> str:
        return f"summary:{session_id}"

    # ===== Session 生命周期 =====

    def create_session(
            self,
            session_id: str,
            metadata: Optional[Dict[str, Any]] = None
    ) -> ConversationHistory:
        """创建新会话"""
        history = ConversationHistory(
            session_id=session_id,
            metadata=metadata or {}
        )

        if self.storage_type == "memory":
            self.sessions[session_id] = history
        # Redis 模式：key 在首次 add_message 时才创建，create_session 不分配 Redis 资源。

        logger.debug(f"Created session: {session_id}")
        return history

    def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        """获取（或创建）指定会话的写锁"""
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._session_locks[session_id] = lock
        return lock

    async def add_message(
            self,
            session_id: str,
            role: str,
            content: str
    ):
        """添加消息到会话历史（写入后 fire-and-forget 触发增量压缩）"""
        # 周期性触发全量过期清理（60s 节流，memory 模式生效）
        now = time.monotonic()
        if now - self._last_evict_at > 60:
            self._evict_expired_sessions()
            self._last_evict_at = now

        if self.storage_type == "redis" and self.redis_client:
            await self._add_message_redis(session_id, role, content)
        else:
            await self._add_message_memory(session_id, role, content)

    async def _add_message_memory(self, session_id: str, role: str, content: str):
        """Memory 模式：写入 ConversationHistory，压缩异步执行不阻塞写入"""
        async with self._get_session_lock(session_id):
            history = self.get_session(session_id)

            if history is None:
                history = self.create_session(session_id)

            history.add_message(role, content)

            # fire-and-forget 增量压缩：快照必要数据后释放锁，后台执行
            should_compress = (
                self.entropy_manager
                and not self._compressing.get(session_id)
            )
            if should_compress:
                # 快照压缩所需的区间数据（持锁时完成，避免与后续 add_message 竞争）
                messages_snapshot = list(history.messages)
                start_snapshot = history._uncompressed_start
                self._compressing[session_id] = True
            else:
                messages_snapshot = None
                start_snapshot = 0

        if messages_snapshot is not None:
            asyncio.create_task(
                self._compress_memory_async(
                    session_id, history, messages_snapshot, start_snapshot,
                )
            )

        logger.debug(f"Added {role} message to session {session_id}")

    async def _add_message_redis(self, session_id: str, role: str, content: str):
        """Redis 模式：LPUSH 工作记忆，压缩异步执行不阻塞写入"""
        async with self._get_session_lock(session_id):
            msg = {
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat(),
            }
            msg_json = json.dumps(msg, ensure_ascii=False)

            wm_key = self._wm_key(session_id)
            summary_key = self._summary_key(session_id)
            await asyncio.to_thread(
                lambda: (
                    self.redis_client.lpush(wm_key, msg_json),
                    self.redis_client.expire(wm_key, self.ttl_seconds),
                    self.redis_client.expire(summary_key, self.ttl_seconds),
                )
            )

            should_compress = (
                self.entropy_manager
                and not self._compressing.get(session_id)
            )
            if should_compress:
                self._compressing[session_id] = True
            else:
                should_compress = False

        if should_compress:
            asyncio.create_task(
                self._compress_redis_async(session_id)
            )

        logger.debug(f"Added {role} message to session {session_id}")

    # ===== 异步后台压缩任务 =====

    async def _compress_memory_async(
        self,
        session_id: str,
        history: ConversationHistory,
        messages_snapshot: List[Dict],
        start_snapshot: int,
    ):
        """后台执行 memory 模式增量压缩（fire-and-forget 任务入口）"""
        try:
            await self._maybe_compress_incremental_memory(
                history, messages_snapshot, start_snapshot,
            )
        except Exception as e:
            logger.warning(
                f"后台压缩失败 (memory, session={session_id}): {e}"
            )
        finally:
            self._compressing.pop(session_id, None)

    async def _compress_redis_async(self, session_id: str):
        """后台执行 Redis 模式增量压缩（fire-and-forget 任务入口）"""
        try:
            await self._maybe_compress_incremental_redis(session_id)
        except Exception as e:
            logger.warning(
                f"后台压缩失败 (redis, session={session_id}): {e}"
            )
        finally:
            self._compressing.pop(session_id, None)

    # ===== 增量压缩（memory 模式）=====

    async def _maybe_compress_incremental_memory(
        self,
        history: ConversationHistory,
        messages: Optional[List[Dict]] = None,
        start: Optional[int] = None,
    ):
        """Memory 模式增量压缩

        Args:
            history: 会话历史对象（用于原地替换 messages + 更新 _uncompressed_start）
            messages: 消息快照（异步模式传入，避免持锁期间读可变列表）
            start: _uncompressed_start 快照
        """
        if messages is None:
            messages = history.messages
        if start is None:
            start = history._uncompressed_start
        keep_recent = 5  # 保留最近 5 条不动

        # 可压缩区间: [start, len(messages) - keep_recent)
        compressible_end = len(messages) - keep_recent
        if compressible_end <= start:
            return  # 可压缩部分不足

        compressible = messages[start:compressible_end]

        # 熵检查：仅当高熵时才触发压缩（encode 为 CPU 密集，下线程避免阻塞事件循环）
        entropy = await asyncio.to_thread(
            self.entropy_manager.estimate_entropy, compressible
        )
        if entropy["entropy_level"] != "high":
            return  # 不满足压缩条件，跳过

        logger.info(
            f"📊 会话 {history.session_id} 未压缩部分熵等级: high "
            f"(消息数: {entropy['total_messages']}, "
            f"重复率: {entropy['duplicate_rate']:.1%})"
        )

        # 执行压缩
        cleaned = await self._do_compress(compressible, entropy)

        # 修正 role: system → assistant（兼容 get_history 过滤）
        for msg in cleaned:
            if msg.get("role") == "system":
                msg["role"] = "assistant"

        # 替换原区间，更新压缩边界
        history.messages = messages[:start] + cleaned + messages[compressible_end:]
        history._uncompressed_start = start + len(cleaned)

        logger.info(
            f"📦 增量压缩完成: {len(compressible)} 条 → {len(cleaned)} 条摘要 "
            f"(session={history.session_id}, 未压缩边界={history._uncompressed_start})"
        )

    # ===== 增量压缩（Redis 模式）=====

    async def _maybe_compress_incremental_redis(self, session_id: str):
        """Redis 模式增量压缩：旧消息从 List 右端读取 → 压缩 → 追加摘要 → LTRIM

        策略：
        - 保留最近 keep_recent 条消息在 List 中不动
        - 对更旧的消息（List 右端）执行熵检查（high 时才压缩）
        - 压缩摘要增量追加到 summary:String
        - LTRIM 裁剪 List 只保留最近 keep_recent 条
        """
        wm_key = self._wm_key(session_id)
        keep_recent = 5  # 保留最近 5 条不动

        # 获取 List 长度
        wm_len = await asyncio.to_thread(self.redis_client.llen, wm_key)
        if wm_len <= keep_recent + 1:  # 至少需要 1 条可压缩消息
            return

        # 读取压缩窗口：List 右端（最旧）的消息
        # LPUSH 使最新消息在 index=0，最旧在右端，所以 LRANGE keep_recent -1 取的是旧消息
        compressible_raw = await asyncio.to_thread(
            self.redis_client.lrange, wm_key, keep_recent, -1
        )
        # LRANGE 返回按 index 正序（0→-1），即最新→最旧。反转获得时间正序（旧→新）
        compressible_raw.reverse()
        compressible = [json.loads(m) for m in compressible_raw]

        # 熵检查：仅当高熵时才触发压缩
        entropy = await asyncio.to_thread(
            self.entropy_manager.estimate_entropy, compressible
        )
        if entropy["entropy_level"] != "high":
            return  # 不满足压缩条件，跳过

        logger.info(
            f"📊 会话 {session_id} 工作记忆熵等级: high "
            f"(消息数: {entropy['total_messages']}, "
            f"重复率: {entropy['duplicate_rate']:.1%})"
        )

        # 执行压缩（去重 + LLM 摘要）
        cleaned = await self._do_compress(compressible, entropy)

        # 修正 role: system → assistant
        for msg in cleaned:
            if msg.get("role") == "system":
                msg["role"] = "assistant"

        # 写入摘要（每行一个 JSON 消息）
        new_summaries = "\n".join(
            json.dumps(msg, ensure_ascii=False) for msg in cleaned
        )

        # 使用 Lua 脚本原子地执行：追加摘要 + 裁剪 List
        summary_key = self._summary_key(session_id)
        try:
            result = await asyncio.to_thread(
                self._compress_script,
                keys=[wm_key, summary_key],
                args=[keep_recent, self.ttl_seconds, new_summaries],
            )
            if hasattr(result, 'get') and result.get('ok'):
                logger.info(
                    f"📦 增量压缩完成: {len(compressible)} 条 → {len(cleaned)} 条摘要 "
                    f"(session={session_id})"
                )
        except Exception as e:
            # Lua 脚本失败降级：手动执行追加 + 裁剪
            logger.warning(f"Lua 压缩脚本执行失败，降级手动处理: {e}")
            await self._compress_fallback_redis(
                session_id, wm_key, summary_key, keep_recent, new_summaries,
                len(compressible), len(cleaned)
            )

    async def _compress_fallback_redis(
            self, session_id: str, wm_key: str, summary_key: str,
            keep_recent: int, new_summaries_text: str,
            old_count: int, new_count: int,
    ):
        """Redis 压缩降级路径：GET + SETEX + LTRIM"""
        old_summaries = await asyncio.to_thread(
            self.redis_client.get, summary_key
        ) or ""
        combined = (
            old_summaries + "\n" + new_summaries_text
            if old_summaries else new_summaries_text
        )
        await asyncio.to_thread(
            lambda: (
                self.redis_client.setex(summary_key, self.ttl_seconds, combined),
                self.redis_client.ltrim(wm_key, 0, keep_recent - 1),
                self.redis_client.expire(wm_key, self.ttl_seconds),
            )
        )
        logger.info(
            f"📦 增量压缩完成(fallback): {old_count} 条 → {new_count} 条摘要 "
            f"(session={session_id})"
        )

    async def _do_compress(
            self, messages: List[Dict], entropy: Dict[str, Any]
    ) -> List[Dict]:
        """执行压缩流程：去重 + LLM摘要"""
        cleaned = messages
        # 去重（重复率 > 0.1 才执行）
        if entropy.get("duplicate_rate", 0) > 0.1:
            cleaned = await asyncio.to_thread(
                self.entropy_manager.deduplicate_messages, cleaned
            )

        # LLM 摘要（或截断降级）
        compressed = await self.entropy_manager._compress_older_messages(
            cleaned, entropy=entropy
        )
        return compressed

    # ===== 过期管理 =====

    def _is_expired(self, session: ConversationHistory) -> bool:
        """检查会话是否过期（基于 last_updated）"""
        return datetime.now() - session.last_updated > timedelta(seconds=self.ttl_seconds)

    def _evict_expired_sessions(self):
        """惰性清理所有过期会话（memory 模式）"""
        if self.storage_type != "memory":
            return
        expired_ids = [
            sid for sid, s in self.sessions.items()
            if self._is_expired(s)
        ]
        for sid in expired_ids:
            logger.debug(f"会话 {sid} 已过期，自动清除（TTL={self.ttl_seconds}s）")
            self.sessions.pop(sid, None)
            self._session_locks.pop(sid, None)
            self._compressing.pop(sid, None)

    def get_session(self, session_id: str) -> Optional[ConversationHistory]:
        """获取会话历史（惰性过期检查）"""
        if self.storage_type == "memory":
            session = self.sessions.get(session_id)
            if session is None:
                return None
            if self._is_expired(session):
                logger.info(f"会话 {session_id} 已过期，惰性清除（TTL={self.ttl_seconds}s）")
                self.sessions.pop(session_id, None)
                self._session_locks.pop(session_id, None)
                self._compressing.pop(session_id, None)
                return None
            return session
        elif self.storage_type == "redis" and self.redis_client:
            return self._load_from_redis(session_id)
        return None

    # ===== 会话恢复 =====

    async def restore_session(
            self,
            session_id: str,
            messages: List[Dict[str, str]],
    ) -> bool:
        """从 SQLite 回填会话历史到短期记忆（批量、幂等）

        用于"最近会话恢复"：服务重启或 TTL 过期后短期记忆清空，续聊时
        从权威源 SQLite 重建完整消息历史，供 _retrieve_memories 消费。

        Args:
            session_id: 会话 ID
            messages: 消息列表（按时间正序），每条含 role/content/timestamp

        Returns:
            True 表示本次执行了回填；False 表示跳过（空/已有消息）
        """
        if not messages:
            return False

        if self.storage_type == "redis" and self.redis_client:
            return await self._restore_session_redis(session_id, messages)

        async with self._get_session_lock(session_id):
            history = self.get_session(session_id)
            if history is not None and history.messages:
                return False  # 已有消息，视为已恢复
            if history is None:
                history = self.create_session(session_id)

            history.messages = messages
            history.last_updated = datetime.now()

            # 回填后异步触发压缩检查（不阻塞恢复流程）
            if self.entropy_manager:
                asyncio.create_task(
                    self._compress_memory_async(
                        session_id, history, list(history.messages),
                        history._uncompressed_start,
                    )
                )

        logger.info(
            f"[MemoryRestore] session={session_id} 回填 {len(messages)} 条消息"
        )
        return True

    async def _restore_session_redis(
            self, session_id: str, messages: List[Dict[str, str]],
    ) -> bool:
        """Redis 模式：从 SQlite 回填消息到 Redis List"""
        async with self._get_session_lock(session_id):
            wm_key = self._wm_key(session_id)
            summary_key = self._summary_key(session_id)
            existing_len = await asyncio.to_thread(self.redis_client.llen, wm_key)
            if existing_len > 0:
                return False  # 已有消息，视为已恢复

            # 按时间正序逐条 LPUSH，保持 Redis List 的约定：最新消息在左侧。
            if messages:
                pipe = self.redis_client.pipeline()
                for msg in messages:
                    pipe.lpush(wm_key, json.dumps({
                        "role": msg.get("role", ""),
                        "content": msg.get("content", ""),
                        "timestamp": msg.get("timestamp", datetime.now().isoformat()),
                    }, ensure_ascii=False))
                pipe.expire(wm_key, self.ttl_seconds)
                pipe.expire(summary_key, self.ttl_seconds)
                await asyncio.to_thread(pipe.execute)

            # 回填后执行压缩检查
            if self.entropy_manager and existing_len == 0 and messages:
                await self._maybe_compress_incremental_redis(session_id)

        logger.info(
            f"[MemoryRestore] session={session_id} 回填 {len(messages)} 条消息到 Redis"
        )
        return True

    # ===== 消息读取 =====

    async def get_recent_messages(
            self,
            session_id: str,
            limit: Optional[int] = 50
    ) -> List[Dict[str, str]]:
        """获取最近的消息（读取时不做压缩，压缩已在写入时完成）"""
        history = self.get_session(session_id)
        if history:
            return history.get_recent_messages(limit)
        return []

    async def get_history(
            self,
            session_id: str,
            limit: int = 10
    ) -> List[Dict[str, str]]:
        """获取历史对话（OpenAI 格式，用于 Agent Loop）"""
        # get_recent_messages 已处理熵管理，这里只做格式转换
        messages = await self.get_recent_messages(session_id, limit * 2)

        # 转换为 OpenAI 格式（只保留 user 和 assistant 消息）
        openai_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in messages
            if msg["role"] in ["user", "assistant"]
        ]

        return openai_messages

    def get_all_messages(self, session_id: str) -> List[Dict[str, str]]:
        """获取会话的所有消息（含 tool 类型，不做格式过滤）"""
        history = self.get_session(session_id)
        if history:
            return list(history.messages)
        return []

    # ===== 会话清除 =====

    def clear_session(self, session_id: str):
        """清空会话"""
        if self.storage_type == "memory":
            self.sessions.pop(session_id, None)
            self._session_locks.pop(session_id, None)
            self._compressing.pop(session_id, None)
        elif self.storage_type == "redis" and self.redis_client:
            keys = [
                self._wm_key(session_id),
                self._summary_key(session_id),
            ]
            self.redis_client.delete(*keys)

        logger.debug(f"Cleared session: {session_id}")

    # ===== 子会话 =====

    def get_sub_sessions(self, main_session_id: str) -> List[ConversationHistory]:
        """获取主会话下的所有子会话"""
        prefix = f"{main_session_id}:"
        if self.storage_type == "memory":
            return [
                h for sid, h in self.sessions.items()
                if sid.startswith(prefix)
            ]
        elif self.storage_type == "redis" and self.redis_client:
            result = []
            cursor = 0
            pattern = self._wm_key(prefix) + "*"
            while True:
                cursor, keys = self.redis_client.scan(
                    cursor=cursor, match=pattern, count=100
                )
                for key in keys:
                    sub_id = key[len("wm:"):]
                    history = self._load_from_redis(sub_id)
                    if history:
                        result.append(history)
                if cursor == 0:
                    break
            return result
        return []

    def merge_sub_session(
            self,
            main_session_id: str,
            sub_session_id: str,
            summary_text: str,
            role: str = "assistant"
    ):
        """将子会话的摘要合并到主会话，然后清除子会话"""
        if self.storage_type == "memory":
            main_session = self.get_session(main_session_id)
            if main_session is None:
                main_session = self.create_session(main_session_id)
            main_session.add_message(role, summary_text)
            self.clear_session(sub_session_id)
        elif self.storage_type == "redis" and self.redis_client:
            msg = {
                "role": role,
                "content": summary_text,
                "timestamp": datetime.now().isoformat(),
            }
            wm_key = self._wm_key(main_session_id)
            summary_key = self._summary_key(main_session_id)
            self.redis_client.lpush(wm_key, json.dumps(msg, ensure_ascii=False))
            self.redis_client.expire(wm_key, self.ttl_seconds)
            self.redis_client.expire(summary_key, self.ttl_seconds)
            self.clear_session(sub_session_id)

        logger.debug(f"Merged sub-session {sub_session_id} into {main_session_id}")

    # ===== Redis 读写 =====

    def _load_from_redis(self, session_id: str) -> Optional[ConversationHistory]:
        """从 Redis 重建 ConversationHistory（摘要 + 工作记忆拼接）

        读取时合并两条路径：
        1. summary:String — 已压缩的历史摘要（JSON 消息逐行）
        2. wm:List — 未压缩的工作记忆（LPUSH 最新在前，反转还原时序）
        合并后摘要在前、工作记忆在后，按时间正序排列。
        """
        if not self.redis_client:
            return None

        try:
            wm_key = self._wm_key(session_id)
            summary_key = self._summary_key(session_id)

            # Pipeline 一次取回两个 key
            pipe = self.redis_client.pipeline()
            pipe.lrange(wm_key, 0, -1)
            pipe.get(summary_key)
            working_raw, summaries_raw = pipe.execute()

            messages = []
            summary_count = 0

            # 摘要在前（时间更早）
            if summaries_raw:
                for line in summaries_raw.split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        messages.append(json.loads(line))
                        summary_count += 1
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse summary line: {line[:50]}...")

            # 工作记忆在后（反转 LPUSH 顺序获得时间正序）
            if working_raw:
                for raw in reversed(working_raw):
                    try:
                        messages.append(json.loads(raw))
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to parse working message: {raw[:50]}...")

            if not messages:
                return None

            return ConversationHistory(
                session_id=session_id,
                messages=messages,
                _uncompressed_start=summary_count,
            )
        except Exception as e:
            logger.error(f"Failed to load from Redis: {e}")
            return None
