"""对靠近阈值的长块复核局部证据。只使用本次检索已返回的正文。"""

import math
import re
from typing import Any

import numpy as np
from loguru import logger

from .entity_index import MedicalEntityIndex

# 单路在 RRF(k=60) 中贡献的最大值。超过此值才有两路独立支持。
RRF_K = 60
ENTITY_BONUS = 0.25
MAX_PASSAGES = 3
# 这些词只表明资料类型，单独出现不能证明候选涉及正在查询的对象。
_GENERIC = frozenset(
    {
        "编码",
        "代码",
        "分类",
        "ICD",
        "指南",
        "处理",
        "哪些",
        "资料",
        "日常",
        "饮食",
        "临床",
        "知识",
        "怎么",
        "什么",
        "如何",
        "相关",
        "建议",
        "健康",
        "生活",
        "规范",
    }
)


def _section(text: str, terms: set[str]) -> str:
    """按空行选择有主题词的短段落，不把查询拼进候选文本。"""
    topics = terms - _GENERIC
    if not topics:
        return ""
    best, score = "", (0, 0)
    for paragraph in re.split(r"\n\s*\n", text):
        part = paragraph.strip()[:192]
        if len(part) < 5 or part.startswith(("【免责声明】", "免责声明")):
            continue
        matched = {term for term in terms if term in part}
        if matched & topics:
            evidence = (len(matched), sum(map(len, matched)))
            if evidence > score:
                best, score = part, evidence
    return best


def verify_passages(
    query: str,
    query_vector: Any,
    hits: list[dict[str, Any]],
    entity_scores: dict[str, float],
    threshold: float,
    index: MedicalEntityIndex,
    encoder: Any,
) -> dict[str, float]:
    """优先逐篇复核，整次查询最多批量编码一次，失败时保留原有门槛。"""
    if not entity_scores or not hits or query_vector is None or threshold <= 0:
        return {}
    eligible = set()
    candidates: dict[str, tuple[float, str, str]] = {}
    singles: dict[str, tuple[float, str, str]] = {}
    for hit in hits:
        doc = hit["_doc_id"]
        rel = hit["_relevance"]
        if rel is None or round(rel, 4) >= threshold:
            eligible.add(doc)
            continue
        if (
            not doc
            or not math.isfinite(rel)
            or threshold - rel > 0.10
            or entity_scores.get(doc, 0.0) < 0.8
            or not hit["distance"] > 0
        ):
            continue
        group = candidates if hit["distance"] > 1 / (RRF_K + 1) else singles
        if doc not in group or rel > group[doc][0]:
            group[doc] = (rel, str(hit["id"]), hit["_text"])

    remaining = [item for doc, item in candidates.items() if doc not in eligible]
    if not remaining:
        return {}
    terms = set(index._extract_entities(query))
    parts: dict[str, str] = {}
    for _, key, text in sorted(remaining, key=lambda row: -row[0]):
        if section := _section(text, terms):
            parts[key] = section
        if len(parts) == MAX_PASSAGES:
            break
    # 没有整块过线时，用空余名额核验同篇更接近问题的段落。短文挤占
    # BM25 名次后，同一长文的最佳语义块可能只在向量一路入围。
    # 必须已有双路近阈值的主题段落，绝不借用其他文档的分数或改写排名。
    if not eligible and 0 < len(parts) < MAX_PASSAGES:
        alternates = [
            item
            for doc, item in singles.items()
            if doc in candidates
            and candidates[doc][1] in parts
            and item[0] > candidates[doc][0]
        ]
        for _, key, text in sorted(alternates, key=lambda row: -row[0]):
            if (section := _section(text, terms)) and section not in parts.values():
                parts[key] = section
            if len(parts) == MAX_PASSAGES:
                break
    if not parts:
        return {}
    try:
        vectors = encoder.encode(list(parts.values()), normalize_embeddings=True)
        result = {}
        for key, vector in zip(parts, vectors, strict=True):
            score = float(np.dot(query_vector, vector))
            if math.isfinite(score):
                result[key] = max(-1.0, min(score, 1.0))
        return result
    except Exception as exc:
        logger.warning("Passage verification unavailable ({})", type(exc).__name__)
        return {}
