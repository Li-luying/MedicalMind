"""在固定候选上重排。只需要块 ID、文档 ID、各路名次、相关度和实体分。"""

import math
from collections.abc import Sequence
from typing import Any, TypeGuard

from .config import FUSION_WEIGHTS
from .datasets import Record

RRF_K = 60
DOCUMENT_GATE = "document_first_v1"
CHUNK_GATE = "chunk_first_v2"


def _number(value: Any) -> TypeGuard[float | int]:
    return type(value) in (float, int) and math.isfinite(value)


def validate_weights(weights: Sequence[float]) -> None:
    if (
        len(weights) != 3
        or not all(_number(v) and v >= 0 for v in weights)
        or not 0 < weights[0] + weights[1] < math.inf
        or weights[2] > 1
    ):
        raise ValueError(
            "需指定非负的 Dense、BM25 相对权重和 [0, 1] 的实体系数，前两项不能同时为零"
        )


def fuse_channels(
    channels: Record,
    top_k: int,
    weights: Sequence[float] = FUSION_WEIGHTS,
) -> list[str]:
    """按采集时的过滤阶段重放排名，旧快照仍按原始先去重再过滤的顺序。"""
    validate_weights(weights)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k 必须为正数")
    dense, bm25, bonus = weights
    gate = channels.get("min_relevance")
    entity = channels.get("entity")
    policy = channels.get("gate_policy", DOCUMENT_GATE)
    passages = channels.get("passages", {})
    if policy not in (DOCUMENT_GATE, CHUNK_GATE) or not isinstance(passages, dict):
        raise ValueError("未知的过滤策略或段落分")
    if any(not _number(v) or not -1 <= v <= 1 for v in passages.values()):
        raise ValueError("无效的段落相关度")
    if not _number(gate) or not 0 <= gate <= 1 or not isinstance(entity, dict):
        raise ValueError("缺少有效的语义门槛或实体分")
    if any(not _number(v) or not 0 <= v <= 1 for v in entity.values()):
        raise ValueError("实体加成应在 [0, 1] 内")
    scores: dict[str, float] = {}
    chunks: dict[str, tuple[str, float | None]] = {}
    for name, weight in (("dense", dense), ("bm25", bm25)):
        hits = channels.get(name)
        if not isinstance(hits, list):
            raise ValueError(f"{name} 候选缺失")
        seen: set[str] = set()
        for hit in hits[: 3 * top_k]:
            if not isinstance(hit, dict):
                raise ValueError("无效候选")
            key, doc, rel = hit.get("id"), hit.get("doc_id"), hit.get("relevance")
            if (
                not isinstance(key, str)
                or not key.strip()
                or not isinstance(doc, str)
                or not doc.strip()
            ):
                raise ValueError("缺少块或文档 ID")
            if rel is not None and (not _number(rel) or not -1 <= rel <= 1):
                raise ValueError("语义相关度超出范围")
            if key in chunks and chunks[key] != (doc, rel):
                raise ValueError("相同块的文档或相关度不一致")
            if not weight or key in seen:
                continue
            seen.add(key)
            chunks[key] = (doc, rel)
            contribution = weight / (dense + bm25) * (RRF_K + 1) / (RRF_K + len(seen))
            scores[key] = scores.get(key, 0.0) + contribution

    # 同分块的先后会影响“每篇只取最高分块”之后的相关度门控。
    # 用检索时另存的 Milvus 顺序打破平局，不能根据标注或过滤后的排名选择。
    original = channels.get("hybrid_order", [])
    if not isinstance(original, list) or any(not isinstance(x, str) for x in original):
        raise ValueError("无效的原始排名")
    tie_break = {key: i for i, key in enumerate(original)}
    candidates = sorted(
        scores, key=lambda k: (-scores[k], tie_break.get(k, len(original)))
    )[: 3 * top_k]

    def final(key: str) -> float:
        return min(1.0, scores[key] + bonus * entity.get(chunks[key][0], 0.0))

    # Python 稳定排序，封顶同分时保留 RRF 名次。相同文档的不同块不能合并投票。
    ranked: dict[str, float | None] = {}
    for key in sorted(candidates, key=final, reverse=True):
        doc, rel = chunks[key]
        if policy == CHUNK_GATE and gate and rel is not None:
            # 只在具备两路排名和实体信号的配置下使用段落复核。
            if dense and bm25 and bonus:
                rel = max(rel, passages.get(key, rel))
            if round(rel, 4) < gate:
                continue
        ranked.setdefault(doc, rel)
        if len(ranked) == top_k:
            break
    return [
        doc
        for doc, rel in ranked.items()
        if not gate or rel is None or round(rel, 4) >= gate
    ]
