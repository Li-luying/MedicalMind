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
import asyncio
import json
import os
import time
from contextvars import Context
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Coroutine, Dict, List, Optional, cast
from uuid import uuid4

from loguru import logger

from .redis_scripts import _CLEAR_LUA, _COMPRESS_LUA, _RELEASE_LUA, _RENEW_LUA, _WRITE_LUA

if TYPE_CHECKING:
    from redis import Redis

# Harness Engineering: 熵管理
try:
    from .entropy_manager import MemoryEntropyManager
    from .embedding import load_embedding_model

    ENTROPY_ENABLED = True
except ImportError:
    logger.warning("EntropyManager not found, running without entropy management")
    ENTROPY_ENABLED = False

_KEEP_RECENT = 5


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
        if hasattr(self, "_initialized"):
            # 历史查询或 SQLite 回填可能先于 SwarmCoordinator 创建单例。
            if (
                self.storage_type == "redis"
                and llm_client is not None
                and self.entropy_manager
                and self.entropy_manager.llm_client is None
            ):
                self.entropy_manager.llm_client = llm_client
            return

        configured_storage = storage_type or os.getenv(
            "SHORT_TERM_MEMORY_STORAGE", "memory"
        )
        self.storage_type: str = (configured_storage or "").strip().lower()
        if self.storage_type not in {"memory", "redis"}:
            raise ValueError(
                "SHORT_TERM_MEMORY_STORAGE must be 'memory' or 'redis'"
            )

        if ttl_seconds is None:
            ttl_seconds = self._env_int("SHORT_TERM_MEMORY_TTL", 3600)
        if ttl_seconds <= 0:
            raise ValueError("SHORT_TERM_MEMORY_TTL must be greater than 0")
        self.ttl_seconds = ttl_seconds
        if self.storage_type == "redis":
            self._lock_ttl_ms = self._env_int("SHORT_TERM_COMPRESS_LOCK_TTL_MS", 30000)
            interval = self._env_int("SHORT_TERM_COMPRESS_RENEW_INTERVAL_MS", 10000)
            self._compression_timeout = self._env_int("SHORT_TERM_COMPRESS_TIMEOUT_SECONDS", 120)
            if not 0 < interval < self._lock_ttl_ms <= 2147483647:
                raise ValueError("Redis compression requires 0 < renew interval < lock TTL (ms)")
            if self._compression_timeout <= 0 or ttl_seconds > 2147483647:
                raise ValueError("Invalid Redis compression timeout or memory TTL")
            self._renew_interval = interval / 1000

        self.sessions: Dict[str, ConversationHistory] = {}
        # 同进程写入与回填串行化，锁外执行压缩。
        self._session_locks: Dict[str, asyncio.Lock] = {}
        # per-session 压缩防重入标志：避免同一会话的多个压缩任务并发执行
        self._compressing: Dict[str, asyncio.Task[None]] = {}
        # 全量过期清理的节流时间戳（monotonic），避免每次写入都 O(n) 全扫
        self._last_evict_at: float = 0.0
        self._compression_tasks: set[asyncio.Task[None]] = set()
        self.redis_client: Optional["Redis"] = None
        self.entropy_manager: Optional[MemoryEntropyManager] = None

        # Harness Engineering: 熵管理器
        if ENTROPY_ENABLED:
            embedding_client = load_embedding_model()
            self.entropy_manager = MemoryEntropyManager(
                embedding_client=embedding_client, llm_client=llm_client
            )
            logger.debug("✅ Entropy management enabled for short-term memory")
        if self.storage_type == "redis":
            try:
                self.redis_client = self._new_redis_client(redis_config)
                self.redis_client.ping()
                self._compress_script = self.redis_client.register_script(_COMPRESS_LUA)
                self._renew_script = self.redis_client.register_script(_RENEW_LUA)
                self._release_script = self.redis_client.register_script(_RELEASE_LUA)
                self._write_script = self.redis_client.register_script(_WRITE_LUA)
                logger.info("ShortTermMemory initialized with Redis")
            except Exception as exc:
                logger.error("Redis initialization failed ({}), using memory", type(exc).__name__)
                self.storage_type = "memory"
                self.redis_client = None
        else:
            logger.info("ShortTermMemory initialized with in-memory storage")
        self._initialized = True

    @classmethod
    def _new_redis_client(cls, config: Optional[Dict[str, Any]] = None) -> "Redis":
        import redis

        config = config or cls._redis_config_from_env()
        return redis.Redis(
            host=config.get("host", "localhost"),
            port=config.get("port", 6379),
            db=config.get("db", 0),
            password=config.get("password"),
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=True,
        )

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

    @classmethod
    def _redis_keys(cls, session_id: str) -> list[str]:
        return [cls._wm_key(session_id), cls._summary_key(session_id), f"compress_lock:{session_id}"]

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

            # 持锁时拍快照和登记任务，压缩协程在让出事件循环后执行。
            self._start_memory_compression(session_id, history)

        logger.debug(f"Added {role} message to session {session_id}")

    def _write_redis(
        self, session_id: str, messages: List[Dict[str, str]], *, restore: bool = False,
    ) -> bool:
        """共享追加、回填和合并入口，LPUSH 与 TTL 更新在同一脚本中执行。"""
        # 续聊每轮都会尝试回填。命中时避免序列化和传输全部 SQLite 历史，
        # 未命中时仍由 Lua 原子复查，不能依赖本次预检保证幂等。
        if restore and self.redis_client and self.redis_client.exists(self._wm_key(session_id)):
            return False
        raw = [
            json.dumps({
                "role": msg.get("role", ""),
                "content": msg.get("content", ""),
                "timestamp": msg.get("timestamp", datetime.now().isoformat()),
            }, ensure_ascii=False)
            for msg in messages
        ]
        return bool(self._write_script(
            keys=self._redis_keys(session_id),
            args=[self.ttl_seconds, "restore" if restore else "append", *raw],
        ))

    async def _add_message_redis(self, session_id: str, role: str, content: str) -> None:
        async with self._get_session_lock(session_id):
            await asyncio.to_thread(
                self._write_redis, session_id, [{"role": role, "content": content}],
            )
        self._start_redis_compression(session_id)

    # ===== 异步后台压缩任务 =====

    def _start_memory_compression(self, session_id: str, history: ConversationHistory) -> None:
        if self.entropy_manager and session_id not in self._compressing:
            self._track_compression(
                session_id,
                self._compress_memory_async(
                    session_id, history, list(history.messages), history._uncompressed_start,
                ),
            )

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

    def _start_redis_compression(self, session_id: str) -> Optional[asyncio.Task[None]]:
        """同一事件循环内合并重复触发。跨进程互斥仅依赖 Redis。"""
        if not self.entropy_manager or self._compressing.get(session_id):
            return None

        return self._track_compression(session_id, self._compress_redis_async(session_id))

    def _track_compression(
        self, session_id: str, work: Coroutine[Any, Any, None],
    ) -> asyncio.Task[None]:
        def finished(task: asyncio.Task[None]) -> None:
            # 即使任务尚未进入协程就被取消，done callback 也能回收标记。
            self._compression_tasks.discard(task)
            if self._compressing.get(session_id) is task:
                self._compressing.pop(session_id, None)

        # 后台模型调用不继承问诊 Trace，避免在请求结束后收集摘要或上游错误。
        task = Context().run(asyncio.create_task, work)
        self._compressing[session_id] = task
        self._compression_tasks.add(task)
        task.add_done_callback(finished, context=Context())
        return task

    async def shutdown(self) -> None:
        """回收本循环的两种后台压缩任务，Redis 任务需完成比较解锁。"""
        loop = asyncio.get_running_loop()
        tasks = [task for task in self._compression_tasks if task.get_loop() is loop]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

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
        if self.entropy_manager is None:
            return
        if messages is None:
            messages = history.messages
        if start is None:
            start = history._uncompressed_start
        keep_recent = _KEEP_RECENT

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

        if not cleaned or any(
            not isinstance(msg.get("content"), str) or not msg["content"].strip()
            for msg in cleaned
        ):
            return

        # 模型等待期间可能有新轮次写入。仅替换仍与快照一致的区间，
        # 保留当前尾部，并丢弃压缩边界已变化的过期结果。
        if history._uncompressed_start != start or history.messages[start:compressible_end] != compressible:
            return
        history.messages[start:compressible_end] = [
            {**msg, "role": "assistant"} if msg.get("role") == "system" else msg
            for msg in cleaned
        ]
        history._uncompressed_start = start + len(cleaned)

        logger.info(
            f"📦 增量压缩完成: {len(compressible)} 条 → {len(cleaned)} 条摘要 "
            f"(session={history.session_id}, 未压缩边界={history._uncompressed_start})"
        )

    # ===== 增量压缩（Redis 模式）=====

    async def _maybe_compress_incremental_redis(self, session_id: str) -> None:
        """直接触发时与自动入口共用同一套调度和互斥规则。"""
        task = self._start_redis_compression(session_id)
        if task is not None:
            await task

    async def _acquire_redis_lock(self, key: str, owner: str) -> bool:
        assert self.redis_client is not None
        # 取消 asyncio.to_thread 不会终止已在线程中发出的 SET。
        # 等它返回后再做比较解锁，避免先解锁、后加锁。
        pending = asyncio.create_task(asyncio.to_thread(
            self.redis_client.set, key, owner, nx=True, px=self._lock_ttl_ms,
        ))
        try:
            return bool(await asyncio.shield(pending))
        except asyncio.CancelledError:
            await asyncio.gather(pending, return_exceptions=True)
            raise

    async def _watch_redis_lock(self, key: str, owner: str) -> None:
        """返回即表示续期失败或已经失锁，调用方应放弃本批摘要。"""
        while True:
            await asyncio.sleep(self._renew_interval)
            renewed = await asyncio.to_thread(
                self._renew_script, keys=[key], args=[owner, self._lock_ttl_ms],
            )
            if renewed != 1:
                return

    async def _release_redis_lock(self, key: str, owner: str) -> None:
        try:
            await asyncio.to_thread(self._release_script, keys=[key], args=[owner])
        except Exception as exc:
            logger.warning("Redis 压缩锁释放未确认，等待过期 ({})", type(exc).__name__)

    async def _compress_redis_async(self, session_id: str) -> None:
        keys = self._redis_keys(session_id)
        lock = keys[2]
        owner = str(uuid4())
        # SET 或提交响应丢失时也只能按 UUID 尝试解锁，不重放提交。
        release = True
        try:
            if not await self._acquire_redis_lock(lock, owner):
                release = False
                return
            committed = await asyncio.wait_for(
                self._compress_while_owned(keys, owner), timeout=self._compression_timeout,
            )
            release = not committed
        except Exception as exc:
            logger.warning("Redis 增量压缩结果未确认，不重试 ({})", type(exc).__name__)
        finally:
            if release:
                await self._release_redis_lock(lock, owner)

    async def _compress_while_owned(self, keys: list[str], owner: str) -> bool:
        watchdog = asyncio.create_task(self._watch_redis_lock(keys[2], owner))
        prepare = asyncio.create_task(self._prepare_redis_summary(keys, owner))
        try:
            done, _ = await asyncio.wait({watchdog, prepare}, return_when=asyncio.FIRST_COMPLETED)
            if watchdog in done:
                watchdog.result()  # 网络异常交由外层统一处理。
                logger.warning("Redis 压缩锁已失效，丢弃本批结果")
                return False

            batch = prepare.result()
            if batch is None:
                return False
            count, line, oldest, newest = batch
            # compare-and-commit 是唯一写回路径。锁过期时即便续期任务仍在运行也无法提交。
            status = await asyncio.to_thread(
                self._compress_script,
                keys=keys, args=[owner, count, _KEEP_RECENT, self.ttl_seconds, line, oldest, newest],
            )
            if isinstance(status, bytes):
                status = status.decode("ascii")
            if status not in {
                "SUCCESS", "LOCK_LOST", "SESSION_NOT_FOUND", "SESSION_CHANGED", "INVALID_TTL",
                "INVALID_MESSAGE_COUNT", "INVALID_KEY_TYPE", "INVALID_SUMMARY",
            }:
                status = "UNKNOWN"
            if status != "SUCCESS":
                logger.warning("Redis 压缩提交被拒绝 ({})", status)
                return False
            logger.info("Redis 增量压缩完成，已归纳 {} 条消息", count)
            return True
        finally:
            watchdog.cancel()
            prepare.cancel()
            await asyncio.gather(watchdog, prepare, return_exceptions=True)

    def _read_compressible(self, keys: list[str], owner: str) -> list[str]:
        """加锁后若会话已重建，避免对新会话的历史执行旧任务。"""
        assert self.redis_client is not None
        pipe = self.redis_client.pipeline(transaction=True)
        pipe.get(keys[2])
        pipe.lrange(keys[0], _KEEP_RECENT, -1)
        current_owner, raw = pipe.execute()
        return raw if current_owner == owner else []

    async def _prepare_redis_summary(
        self, keys: list[str], owner: str,
    ) -> Optional[tuple[int, str, str, str]]:
        manager = self.entropy_manager
        if manager is None or manager.llm_client is None:
            return None

        raw = await asyncio.to_thread(self._read_compressible, keys, owner)
        count = len(raw)  # 必须取自同一次 LRANGE，且在反转、语义去重前记录。
        if not count:
            return None
        messages = [json.loads(item) for item in reversed(raw)]
        cleaned, entropy = await asyncio.to_thread(manager.prepare_incremental_summary, messages)
        if entropy["entropy_level"] != "high":
            return None

        # Redis 只接受实际生成的语义摘要，不能用截断文本替代失败的 LLM 响应。
        result = await manager._compress_with_llm(cleaned, entropy=entropy, require_summary=True)
        if len(result) != 1:
            return None
        line = json.dumps({**result[0], "role": "assistant"}, ensure_ascii=False)
        return count, line, raw[-1], raw[0]

    async def _do_compress(
            self, messages: List[Dict], entropy: Dict[str, Any]
    ) -> List[Dict]:
        """执行压缩流程：去重 + LLM摘要"""
        assert self.entropy_manager is not None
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

    async def has_working_messages(self, session_id: str) -> bool:
        """在加载整段 SQLite 历史前检查热会话。缺失时仍由恢复写入原子复检。"""
        if self.storage_type == "redis" and self.redis_client:
            return bool(await asyncio.to_thread(self.redis_client.exists, self._wm_key(session_id)))
        history = self.get_session(session_id)
        return bool(history and history.messages)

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

            self._start_memory_compression(session_id, history)

        logger.info(
            f"[MemoryRestore] session={session_id} 回填 {len(messages)} 条消息"
        )
        return True

    async def _restore_session_redis(
            self, session_id: str, messages: List[Dict[str, str]],
    ) -> bool:
        """回填和正常写入共用同一条 Redis 写路径，不持有本地锁等待 LLM。"""
        async with self._get_session_lock(session_id):
            restored = await asyncio.to_thread(self._write_redis, session_id, messages, restore=True)
        if restored:
            self._start_redis_compression(session_id)
        return restored

    # ===== 消息读取 =====

    async def get_recent_messages(
            self,
            session_id: str,
            limit: Optional[int] = 50
    ) -> List[Dict[str, str]]:
        """获取最近的消息（读取时不做压缩，压缩已在写入时完成）"""
        if self.storage_type == "redis":
            history = await asyncio.to_thread(self._load_from_redis, session_id)
        else:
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
            self.redis_client.eval(_CLEAR_LUA, 3, *self._redis_keys(session_id))

    @classmethod
    def clear_deleted_session(cls, session_id: str) -> None:
        """删除请求可能落在未初始化记忆的 Worker，避免为清理加载模型。"""
        instance = cls._instance
        if instance is not None:
            instance.clear_session(session_id)
            if instance.redis_client is not None:
                return
        # 本地降级到 memory 时也要尝试撤销其他 Worker 的 Redis 写回权限。
        if os.getenv("SHORT_TERM_MEMORY_STORAGE", "memory").strip().lower() == "redis":
            with cls._new_redis_client() as client:
                client.eval(_CLEAR_LUA, 3, *cls._redis_keys(session_id))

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
                cursor, keys = cast(tuple[int, list[str]], self.redis_client.scan(
                    cursor=cursor, match=pattern, count=100
                ))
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
            self._write_redis(main_session_id, [{"role": role, "content": summary_text}])
            self.clear_session(sub_session_id)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return  # 兼容无事件循环的同步调用方。
            self._start_redis_compression(main_session_id)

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

            # MULTI/EXEC 保证跨 key 的原子视图，不与提交脚本交错。
            pipe = self.redis_client.pipeline(transaction=True)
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
                        logger.warning("Skipping malformed Redis summary")

            # 工作记忆在后（反转 LPUSH 顺序获得时间正序）
            if working_raw:
                for raw in reversed(working_raw):
                    try:
                        messages.append(json.loads(raw))
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed Redis message")

            if not messages:
                return None

            return ConversationHistory(
                session_id=session_id,
                messages=messages,
                _uncompressed_start=summary_count,
            )
        except Exception as e:
            logger.error("Redis 记忆读取失败 ({})", type(e).__name__)
            return None
