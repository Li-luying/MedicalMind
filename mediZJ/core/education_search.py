"""仅允许本次已校验的独立科普检索读写公共文档缓存。"""
import json
import time
from collections import OrderedDict
from contextvars import ContextVar
from typing import Any


# asyncio.to_thread 会传递 ContextVar，普通工具、知识中心和评测均不设此值。
public_query: ContextVar[str | None] = ContextVar("public_education_query", default=None)
supplemental_search: ContextVar[bool] = ContextVar("supplemental_search", default=False)
_revision = object()


def index_revision() -> object:
    return _revision


def invalidate_index() -> None:
    """写入前在 Milvus 单例的读写锁内更换令牌，包含部分写入后报错的情形。"""
    global _revision
    _revision = object()


class EducationSearchCache:
    """由知识库持有，查缓存和计算未命中的结果均处于同一把客户端锁内。"""

    max_entries = 32
    max_entry_bytes = 256 * 1024
    ttl_seconds = 120

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple, tuple[float, bytes]] = OrderedDict()

    def get(self, key: tuple) -> list[dict[str, Any]] | None:
        entry = self._entries.pop(key, None)
        if entry is None or entry[0] <= time.monotonic():
            return None
        self._entries[key] = entry
        # 解码后每次返回独立对象，引用整理不会污染其他请求。
        return json.loads(entry[1])

    def put(self, key: tuple, documents: list[dict[str, Any]]) -> None:
        # 只保存原始检索文档，无会话、模型输出、格式化后的工具回答或失败记录。
        try:
            payload = json.dumps(documents, ensure_ascii=False, allow_nan=False).encode()
        except (TypeError, ValueError):
            return
        if len(payload) > self.max_entry_bytes:
            return
        self._entries[key] = (time.monotonic() + self.ttl_seconds, payload)
        if len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
