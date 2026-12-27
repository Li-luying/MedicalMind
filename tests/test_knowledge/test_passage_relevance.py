from unittest.mock import Mock

import numpy as np
import pytest

from mediZJ.knowledge.passage_relevance import _section, verify_passages
from tests.test_knowledge.test_relevance_gate import _make_hit, _make_kb, QV


def vec(s):
    return [s, np.sqrt(1 - s * s)]


def test_gate_runs_before_deduplication_and_cutoff():
    hits = [
        _make_hit("none", 0.033, vec(0.49)),
        _make_hit("eligible", 0.032, vec(0.57)),
        _make_hit("eligible", 0.031, vec(0.70), "有依据的段落"),
        _make_hit("other", 0.030, vec(0.82)),
    ]
    kb = _make_kb(hits, QV)
    docs = kb.search("问题", top_k=2, min_relevance=0.65)
    assert [d["metadata"]["doc_id"] for d in docs] == ["eligible", "other"]
    assert docs[0]["content"] == "有依据的段落" and docs[0][
        "relevance"
    ] == pytest.approx(0.70)
    assert docs[0]["relevance_scope"] == "chunk"
    assert len(kb.search("问题", top_k=1, min_relevance=0.65)) == 1


def test_only_matching_source_text_is_encoded_in_one_bounded_batch():
    topic = "病种甲"
    text = "背景介绍\n\n病种甲编码示例\n\n【免责声明】病种甲编码示例"
    hits = [
        {
            "_doc_id": str(i),
            "_relevance": 0.605,
            "distance": 0.031,
            "_text": text,
            "id": i,
        }
        for i in range(12)
    ]
    idx = Mock()
    idx._extract_entities.return_value = [topic, "编码"]
    enc = Mock()
    enc.encode.return_value = [vec(0.78)] * 3
    result = verify_passages(
        "病种甲的编码",
        QV,
        hits,
        dict.fromkeys(map(str, range(12)), 1.0),
        0.65,
        idx,
        enc,
    )
    assert len(result) == 3 and min(result.values()) == pytest.approx(0.78)
    enc.encode.assert_called_once_with(
        ["病种甲编码示例"] * 3, normalize_embeddings=True
    )
    assert _section("疾病编码示例", {"编码"}) == ""
    assert _section("完全无关的正文", {"病种甲"}) == ""


def test_local_cosine_must_independently_meet_original_threshold():
    row = _make_hit("doc", 0.028, vec(0.62), "病种甲的编码示例")
    kb = _make_kb([row], QV)
    kb.entity_index = Mock()
    kb.entity_index.search.return_value = {"doc": 0.95}
    kb.entity_index._extract_entities.return_value = ["病种甲", "编码"]
    query = np.array([QV])
    kb.embedding_model.encode = Mock(
        side_effect=[
            query,
            [vec(0.649)],
            query,
            [vec(0.66)],
            query,
            OSError(),
            query,
            [vec(0.67)],
        ]
    )
    assert kb.search("病种甲编码", min_relevance=0.65) == []
    got = kb.search("病种甲编码", min_relevance=0.65)
    assert got[0]["relevance"] == 0.66 and got[0]["relevance_scope"] == "passage"
    assert kb.search("病种甲编码", min_relevance=0.65) == []
    assert kb.search("病种甲编码", min_relevance=0.71) == []


@pytest.mark.parametrize(
    "rel,entity,rrf",
    [(0.65, 1, 0.03), (0.54, 1, 0.03), (0.62, 0.4, 0.03), (0.6, 1, 1 / 61)],
)
def test_never_promote_weak_single_path_or_absent_candidates(rel, entity, rrf):
    hits = [
        {
            "_doc_id": "a",
            "_relevance": rel,
            "distance": rrf,
            "_text": "病种甲编码示例",
            "id": 3,
        }
    ]
    enc = Mock()
    assert (
        verify_passages("病种甲的编码", QV, hits, {"a": entity}, 0.65, Mock(), enc)
        == {}
    )
    enc.encode.assert_not_called()
