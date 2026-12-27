"""Document replacement and reconstruction using isolated data only."""

from threading import RLock
from unittest.mock import MagicMock

import numpy as np
import pytest

from mediZJ.knowledge import milvus_kb as module
from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase, join_document_chunks


def test_reconstruction_excludes_overlapping_text():
    original = "开头" + "甲乙丙丁戊" * 264 + "结尾"
    parts = MedicalKnowledgeBase._chunk_text(original)
    chunks = [{"content": value, "chunk_id": i} for i, value in enumerate(parts)]
    assert join_document_chunks(chunks[::-1]) == original
    assert join_document_chunks([{"chunk_id": 0, "content": "前"}, {"chunk_id": 1, "content": "后"}]) == "前\n后"


@pytest.mark.parametrize("step", ["embedding", "insert", "flush", "delete", "incomplete"])
def test_failed_replacement_does_not_remove_original(step):
    kb = object.__new__(MedicalKnowledgeBase)
    kb._client_lock = RLock()
    kb.collection_name = "sample"
    kb.embedding_model = MagicMock()
    kb.embedding_model.encode.return_value = np.ones((1, 4))
    kb.get_document_chunks = lambda _id: [{"milvus_id": 1, "content": "原文"}]
    kb.entity_index = MagicMock()
    client = kb.milvus_client = MagicMock()
    client.insert.return_value = {"ids": [2]}
    if step == "embedding":
        kb.embedding_model.encode.side_effect = RuntimeError("model unavailable")
    elif step == "insert":
        client.insert.side_effect = RuntimeError("unavailable")
    elif step == "flush":
        client.flush.side_effect = RuntimeError("unavailable")
    elif step == "delete":
        client.delete.side_effect = [RuntimeError("unavailable"), {}]
        client.get.return_value = [{"id": 1}]
    elif step == "incomplete":
        client.insert.return_value = {"ids": []}

    with pytest.raises(RuntimeError):
        kb.update_document("sample", "新内容", {})

    kb.entity_index.remove_document.assert_not_called()
    if step in {"flush", "delete"}:
        assert client.delete.call_args.kwargs["ids"] == [2]
    else:
        client.delete.assert_not_called()


@pytest.mark.integration
def test_local_milvus_roundtrip_without_remote_models(tmp_path, monkeypatch):
    pytest.importorskip("milvus_lite")

    class FixedEncoder:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **_):
            return np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(module, "load_embedding_model", lambda _: FixedEncoder())
    monkeypatch.setattr(MedicalKnowledgeBase, "_instance", None)
    kb = MedicalKnowledgeBase(db_path=str(tmp_path / "check.db"))
    try:
        assert kb is MedicalKnowledgeBase()
        assert kb.search("空集合") == []
        content = "示例记录甲" * 240 + "结尾"
        doc = {"id": "example", "content": content, "metadata": {"content_hash": "a", "type": "general"}}
        assert kb.add_unique_document(doc) == 2
        assert join_document_chunks(kb.get_document_chunks("example")) == content
        assert kb.search("不存在的分类", filter_type="absent") == []
        with pytest.raises(ValueError):
            kb.add_unique_document(doc)
        assert kb.update_document("example", "新的示例记录乙", {"content_hash": "b", "type": "general"}) == 1
        assert not kb.document_exists_by_hash("a")
        assert kb.document_exists_by_hash("b")
        assert join_document_chunks(kb.get_document_chunks("example")) == "新的示例记录乙"
        results = kb.search("示例记录", top_k=1)
        assert results and results[0]["content"] == "新的示例记录乙"
        assert kb.delete_document("example") == 1
        assert kb.get_document_chunks("example") == []
        assert kb.search("删除后") == []
    finally:
        kb.milvus_client.close()
