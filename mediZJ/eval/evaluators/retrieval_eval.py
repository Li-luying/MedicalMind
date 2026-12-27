"""真实知识库排名是主指标。三路重排、消融和综合分只做诊断。"""

from collections import Counter
from collections.abc import Callable, Sequence
from statistics import fmean
from typing import Any

from ..config import FUSION_WEIGHTS, RETRIEVAL_TOP_K, THRESHOLDS
from ..datasets import (
    Record,
    check_predictions,
    load_cases,
    string_list,
    validate_cases,
)
from ..fusion import CHUNK_GATE, DOCUMENT_GATE, fuse_channels, validate_weights
from ..helpers import temporary_knowledge_base


def _unique(ids: list[str], k: int) -> list[str]:
    return list(dict.fromkeys(doc for doc in ids if doc and doc.strip()))[:k]


def _compute_metrics(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    top_k: int,
) -> dict[str, float]:
    if type(top_k) is not int or top_k < 1 or not string_list(expected_doc_ids):
        raise ValueError("K 必须为正数且至少需要一个相关文档")
    gold = set(expected_doc_ids)
    ranked = _unique(retrieved_doc_ids, top_k)
    positions = [rank for rank, doc in enumerate(ranked, 1) if doc in gold]
    return {
        "hit": float(bool(positions)),
        "precision": len(positions) / top_k,
        "recall": len(positions) / len(gold),
        "mrr": 1 / positions[0] if positions else 0.0,
    }


def _capture_channels(kb: Any, query: str, top_k: int) -> Record:
    from mediZJ.knowledge.milvus_kb import _DEFAULT_MIN_RELEVANCE, _cosine_relevance

    hybrid, vector = kb._hybrid_search(query, top_k, None)
    channels: Record = {
        "entity": kb.entity_index.search(query),
        "min_relevance": _DEFAULT_MIN_RELEVANCE,
    }
    channels["hybrid_order"] = [str(hit["id"]) for hit in hybrid]
    channels["gate_policy"] = CHUNK_GATE
    channels["passages"] = kb._verify_hits(
        query, vector, hybrid, channels["entity"], _DEFAULT_MIN_RELEVANCE
    )
    for name, field, data, params in (
        (
            "dense",
            "dense_vector",
            vector.tolist(),
            {"metric_type": "IP", "params": {"nprobe": 16}},
        ),
        ("bm25", "sparse_vector", query, {"metric_type": "BM25"}),
    ):
        result = kb.milvus_client.search(
            collection_name=kb.collection_name,
            data=[data],
            anns_field=field,
            search_params=params,
            output_fields=["doc_id", "dense_vector"],
            limit=top_k * 3,
        )
        channels[name] = [
            {
                "id": str(hit["id"]),
                "doc_id": hit["entity"]["doc_id"],
                "relevance": _cosine_relevance(
                    vector, hit["entity"].get("dense_vector")
                ),
            }
            for hit in (result[0] if result else [])
        ]
    return channels


def collect_retrieval(
    cases: list[Record],
    kb: Any,
    *,
    top_k: int = RETRIEVAL_TOP_K,
    progress: Callable[[int, int], None] | None = None,
) -> Record:
    """只给检索器原始查询。期望文档类型和关键词均不得用作提示或过滤。"""
    predictions: Record = {}
    for i, case in enumerate(validate_cases("retrieval", cases), 1):
        try:
            rows = kb.search(case["query"], top_k=top_k)
            ranked = _unique([row["metadata"]["doc_id"] for row in rows], top_k)
            prediction: Record = {"ranked": ranked}
        except Exception as exc:
            prediction = {"error": type(exc).__name__}
        else:
            try:
                prediction["channels"] = _capture_channels(kb, case["query"], top_k)
            except Exception as exc:
                # 单路探针失败不应把已测的真实召回变成 0。
                prediction["channel_error"] = type(exc).__name__
        predictions[case["id"]] = prediction
        if progress:
            progress(i, len(cases))
    return predictions


def _diagnose(channels: Record, row: Record, gold: list[str], top_k: int) -> None:
    """沿同一路径区分候选池、排序截断和语义门控；不拿调参后的顺序解释原始结果。"""
    pool = {hit["doc_id"] for name in ("dense", "bm25") for hit in channels[name]}
    before_gate = fuse_channels({**channels, "min_relevance": 0.0}, top_k)
    reproduced = fuse_channels(channels, top_k) == row["retrieved_doc_ids"]
    row["candidate_recall"] = len(pool & set(gold)) / len(set(gold))
    row["before_gate"] = before_gate
    row["losses"] = {}
    for doc in row["missing_doc_ids"]:
        if doc not in pool:
            stage = "candidate"
        elif not reproduced:
            stage = "unresolved"
        elif doc in before_gate:
            stage = "gate"
        else:
            stage = "ranking"
        row["losses"][doc] = stage


def score_retrieval(
    cases: list[Record],
    predictions: Record,
    *,
    top_k: int = RETRIEVAL_TOP_K,
    weights: Sequence[float] = FUSION_WEIGHTS,
) -> Record:
    check_predictions(validate_cases("retrieval", cases), predictions)
    validate_weights(weights)
    profiles = {
        "dense": (1, 0, 0),
        "bm25": (0, 1, 0),
        "rrf": (1, 1, 0),
        "weighted": weights,
    }
    details = []
    errors = channel_errors = 0
    for case in cases:
        pred = predictions[case["id"]]
        gold = case["expected_doc_ids"]
        if not isinstance(pred, dict) or (
            not pred.get("error") and not string_list(pred.get("ranked"), empty=True)
        ):
            raise ValueError(f"{case['id']} 缺少有效检索结果")
        failed = bool(pred.get("error"))
        ranked = [] if failed else _unique(pred["ranked"], top_k)
        row: Record = {
            "case_id": case["id"],
            "expected_doc_ids": gold,
            "retrieved_doc_ids": ranked,
            "metrics": _compute_metrics(ranked, gold, top_k),
            "variants": {},
            "missing_doc_ids": sorted(set(gold) - set(ranked)),
        }
        if failed:
            errors += 1
            row["error"] = pred["error"]
        elif pred.get("channel_error"):
            channel_errors += 1
            row["channel_error"] = pred["channel_error"]
        elif isinstance(pred.get("channels"), dict):
            channel = pred["channels"]
            row["gate_policy"] = channel.get("gate_policy", DOCUMENT_GATE)
            row["min_relevance"] = channel["min_relevance"]
            row["passages_checked"] = len(channel.get("passages", {}))
            for name, params in profiles.items():
                variant = fuse_channels(pred["channels"], top_k, params)
                row["variants"][name] = {
                    "ranked": variant,
                    **_compute_metrics(variant, gold, top_k),
                }
            _diagnose(pred["channels"], row, gold, top_k)
            if row["gate_policy"] == CHUNK_GATE:
                for name, policy in (
                    ("document_first", DOCUMENT_GATE),
                    ("chunk_first", CHUNK_GATE),
                ):
                    ranked_control = fuse_channels(
                        {**channel, "gate_policy": policy, "passages": {}}, top_k
                    )
                    row["variants"][name] = {
                        "ranked": ranked_control,
                        **_compute_metrics(ranked_control, gold, top_k),
                    }
        else:
            raise ValueError(f"{case['id']} 缺少三路候选")
        details.append(row)

    means = {
        key: fmean(row["metrics"][key] for row in details)
        for key in ("recall", "precision", "mrr", "hit")
    }
    recall = means["recall"]
    valid = [row for row in details if row["variants"]]
    variants = {
        name: {key: fmean(row["variants"][name][key] for row in valid) for key in means}
        for name in (*profiles, "document_first", "chunk_first")
        if valid and all(name in row["variants"] for row in valid)
    }
    threshold = THRESHOLDS["retrieval_accuracy"]
    losses = Counter(stage for row in valid for stage in row["losses"].values())
    gold_size = sum(len(set(r["expected_doc_ids"])) for r in valid)
    return {
        "metric": "retrieval_recall",
        "total_cases": len(details),
        "top_k": top_k,
        "score": recall,
        "avg_recall": recall,
        "avg_precision": means["precision"],
        "avg_mrr": means["mrr"],
        "hit_rate": means["hit"],
        "hits": sum(int(row["metrics"]["hit"]) for row in details),
        "composite_score": 0.4 * recall + 0.3 * means["precision"] + 0.3 * means["mrr"],
        "weights": list(weights),
        "variants": variants,
        "variant_cases": len(valid),
        "gate_policies": sorted({row["gate_policy"] for row in valid}),
        "min_relevances": sorted({row["min_relevance"] for row in valid}),
        "passages_checked": sum(row["passages_checked"] for row in valid),
        "unique_gold_docs": len(
            {doc for row in details for doc in row["expected_doc_ids"]}
        ),
        "candidate_recall": fmean(row["candidate_recall"] for row in valid)
        if valid
        else None,
        "losses": dict(losses),
        "filter_loss_rate": losses["gate"] / gold_size if gold_size else None,
        "ranking_differences": sum(
            row["variants"]["weighted"]["ranked"] != row["retrieved_doc_ids"]
            for row in valid
        ),
        "threshold": threshold,
        "errors": errors,
        "channel_errors": channel_errors,
        "pass": recall >= threshold and not errors and not channel_errors,
        "details": details,
    }


async def run_retrieval_eval() -> Record:
    cases = load_cases("retrieval")
    with temporary_knowledge_base() as (kb, _):
        predictions = collect_retrieval(cases, kb)
    return score_retrieval(cases, predictions)
