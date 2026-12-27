from unittest.mock import Mock

import numpy as np
import pytest

from mediZJ.eval.evaluators.retrieval_eval import (
    _compute_metrics,
    collect_retrieval,
    score_retrieval,
)
from mediZJ.eval.fusion import CHUNK_GATE, fuse_channels, validate_weights


def hit(i, doc, rel=0.9):
    return {"id": str(i), "doc_id": doc, "relevance": rel}


def channels(*hits):
    return {
        "dense": list(hits),
        "bm25": list(hits),
        "entity": {},
        "min_relevance": 0.65,
    }


def case(k="a", gold="doc"):
    return {"id": k, "query": "示例", "expected_doc_ids": [gold]}


def test_original_k_is_denominator_and_duplicates_do_not_fill_slots():
    assert _compute_metrics(["n", "n", "d", "d", "c"], ["d", "c", "d"], 2) == {
        "hit": 1.0,
        "precision": 0.5,
        "recall": 0.5,
        "mrr": 0.5,
    }
    assert _compute_metrics(["a"], ["a"], 5)["precision"] == 0.2
    assert _compute_metrics([], ["a"], 5)["mrr"] == 0
    for docs, k in [([], 3), (["x"], 0)]:
        with pytest.raises(ValueError):
            _compute_metrics([], docs, k)


def test_new_order_checks_relevance_before_dedupe_and_truncation_and_replays_old():
    ch = channels(hit(1, "doc", 0.55), hit(2, "doc", 0.71), hit(3, "other"))
    assert fuse_channels(ch, 1) == []
    new = {**ch, "gate_policy": CHUNK_GATE}
    assert fuse_channels(new, 1) == ["doc"]
    ch2 = {**new, "passages": {"1": 0.71}, "entity": {"doc": 1.0}}
    data = score_retrieval(
        [case()], {"a": {"ranked": ["doc"], "channels": ch2}}, top_k=1
    )
    assert data["score"] == 1 and data["ranking_differences"] == 0
    assert data["variants"]["document_first"]["recall"] == 0
    assert data["variants"]["chunk_first"]["recall"] == 1
    assert data["passages_checked"] == 1
    ch3 = {
        **new,
        "dense": [hit(1, "doc", 0.55)],
        "bm25": [hit(1, "doc", 0.55)],
        "passages": {"1": 0.7},
    }
    assert fuse_channels(ch3, 1) == ["doc"] and fuse_channels(ch3, 1, [1, 0, 0]) == []


def test_weighted_rrf_and_tie_break_ignore_labels():
    a, b, c = hit(1, "a"), hit(2, "b"), hit(3, "c")
    ch = {**channels(a, b, c), "bm25": [b, a], "hybrid_order": ["2", "1"]}
    assert fuse_channels(ch, 2) == ["b", "a"]
    assert fuse_channels(ch, 2, (0.95, 0.05, 0)) == ["a", "b"]
    assert fuse_channels({**ch, "entity": {"a": 1}}, 2) == ["a", "b"]
    assert fuse_channels({**ch, "entity": {"a": 1, "b": 1}}, 2) == ["b", "a"]
    assert fuse_channels({**channels(hit(1, "d", None))}, 2) == ["d"]
    assert fuse_channels(channels(hit(1, "d", 0.64999)), 1) == ["d"]
    for bad in [(0, 0, 0), (-1, 1, 0), (float("nan"), 2, 0), (0, 1, 1.01), (1,)]:
        with pytest.raises(ValueError):
            validate_weights(bad)
    for edit in [
        {"entity": {"a": -1}},
        {"min_relevance": None},
        {"dense": None},
        {"bm25": [False]},
        {"dense": [hit(1, "other")]},
        {"dense": [hit(1, "", 0.5)]},
        {"dense": [hit(5, "x", 7)]},
        {"gate_policy": "guess"},
        {"hybrid_order": [2]},
        {"passages": {"1": float("inf")}},
    ]:
        with pytest.raises(ValueError):
            fuse_channels({**ch, **edit}, 5)


def test_diagnostics_distinguish_losses_and_never_change_native_score():
    ch = channels(hit(1, "s", 0.4), hit(2, "doc"), hit(3, "n"))
    rows = {
        "a": {"ranked": [], "channels": ch},
        "b": {"ranked": [], "channels": ch},
        "c": {"ranked": [], "channels": ch},
        "d": {"ranked": ["other"], "channels": ch},
    }
    data = score_retrieval(
        [case("a", "absent"), case("b", "s"), case("c", "doc"), case("d")],
        rows,
        top_k=1,
        weights=(1, 0, 0),
    )
    assert data["losses"] == {"candidate": 1, "gate": 1, "ranking": 1, "unresolved": 1}
    assert data["score"] == 0 and data["ranking_differences"] == 1
    for invalid in ({}, {"ranked": []}, {"ranked": [1]}):
        with pytest.raises(ValueError):
            score_retrieval([case()], {"a": invalid})


def test_real_result_independent_of_probes_without_label_injection():
    kb = Mock()
    hit0 = {"id": 2, "entity": {"doc_id": "doc", "dense_vector": [1.0, 0.0]}}
    kb.search.side_effect = [
        [{"metadata": {"doc_id": "doc"}}],
        [{"metadata": {"doc_id": "doc"}}],
        OSError("not public"),
    ]
    kb._hybrid_search.side_effect = [
        ([hit0], np.array([1.0, 0.0])),
        RuntimeError("secret"),
    ]
    kb.entity_index.search.return_value = {}
    kb._verify_hits.return_value = {}
    kb.milvus_client.search.return_value = [[hit0]]
    samples = [case(), case("b"), case("c")]
    progress = []
    result = collect_retrieval(samples, kb, progress=lambda *x: progress.append(x))
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert kb.search.call_args_list[0].args == ("示例",)
    assert kb.search.call_args_list[0].kwargs == {"top_k": 5}
    assert "secret" not in str(result) and "not public" not in str(result)
    stats = score_retrieval(samples, result)
    assert stats["score"] == pytest.approx(2 / 3)
    assert stats["channel_errors"] == stats["errors"] == stats["variant_cases"] == 1
    assert not stats["pass"]
