"""内置用药资料与已有索引的增量导入。"""

from pathlib import Path
from unittest.mock import Mock

import pytest

from mediZJ.knowledge.scripts import import_hardcoded_data as importer


@pytest.fixture
def documents():
    folder = Path(importer.__file__).resolve().parents[1] / "data" / "documents"
    docs = importer.load_documents_from_directory(folder)
    return [d for d in docs if d["metadata"]["filename"] in importer.MEDICATION_SOURCES]


def test_sources_and_incremental_import(documents):
    assert len(documents) == 2
    for doc, (drug, name, host) in zip(
        documents,
        [("布洛芬", "NHS", "www.nhs.uk"), ("对乙酰氨基酚", "FDA", "www.fda.gov")],
        strict=True,
    ):
        meta = doc["metadata"]
        assert meta["disease"] == drug and meta["source"].startswith(name)
        assert doc["content"].splitlines()[-1].startswith(f"https://{host}/")
        assert meta["content_hash"]
    stored = {}
    kb = Mock()
    kb.get_document_chunks.side_effect = lambda key: (
        [stored[key]] if key in stored else []
    )
    kb.document_exists_by_hash.return_value = False
    kb.add_unique_document.side_effect = lambda doc: stored.update({doc["id"]: doc})
    batch = [*documents, {"metadata": {"filename": "custom.txt"}}]
    assert importer.add_missing_medication(kb, batch) == 2
    assert importer.add_missing_medication(kb, batch) == 0
    assert list(stored.values()) == documents
    assert kb.add_unique_document.call_count == 2


def test_preserve_edited_and_renamed_documents(documents):
    kb = Mock()
    kb.get_document_chunks.side_effect = [[{"text": "后台已修改"}], []]
    kb.document_exists_by_hash.return_value = True
    assert importer.add_missing_medication(kb, documents) == 0
    kb.document_exists_by_hash.assert_called_once_with(
        documents[1]["metadata"]["content_hash"]
    )
    kb.add_unique_document.assert_not_called()


def test_incomplete_sources_fail_before_any_writes(documents):
    kb = Mock()
    with pytest.raises(ValueError, match="不完整"):
        importer.add_missing_medication(kb, documents[:1])
    documents[1]["content"] = " "
    with pytest.raises(ValueError, match="不完整"):
        importer.add_missing_medication(kb, documents)
    assert not kb.mock_calls


def test_import_failure_is_not_reported_as_duplicate(documents):
    kb = Mock()
    kb.get_document_chunks.return_value = []
    kb.document_exists_by_hash.return_value = False
    kb.add_unique_document.side_effect = OSError("storage unavailable")
    with pytest.raises(OSError):
        importer.add_missing_medication(kb, documents)


def test_clean_cannot_be_combined_with_incremental_import(monkeypatch):
    monkeypatch.setattr("sys.argv", ["import", "--clean", "--add-medication"])
    with pytest.raises(SystemExit) as exc:
        importer.main()
    assert exc.value.code == 2


def test_incremental_entrypoint_never_cleans_or_bulk_imports(monkeypatch, documents):
    from mediZJ.knowledge import milvus_kb

    kb = Mock()
    kb.get_document_chunks.return_value = []
    kb.document_exists_by_hash.return_value = False
    monkeypatch.setattr(milvus_kb, "MedicalKnowledgeBase", lambda: kb)
    monkeypatch.setattr(importer, "load_documents_from_directory", lambda path: documents)
    monkeypatch.setattr("sys.argv", ["import", "--add-medication"])
    importer.main()
    assert kb.add_unique_document.call_count == 2
    kb.delete_collection.assert_not_called()
    kb.add_documents.assert_not_called()
    kb.search.assert_not_called()


def test_missing_documents_is_not_a_successful_migration(monkeypatch):
    monkeypatch.setattr(importer, "load_documents_from_directory", lambda path: [])
    monkeypatch.setattr("sys.argv", ["import", "--add-medication"])
    with pytest.raises(ValueError, match="为空"):
        importer.main()
