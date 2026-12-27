"""Low-memory inference tests with no model downloads or live services."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from mediZJ.memory import embedding
from mediZJ.memory.onnx_embedding import BgeOnnxEncoder


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    tokenizer = MagicMock()
    tokenizer.encode_batch.side_effect = lambda batch: [
        SimpleNamespace(ids=[len(s)], attention_mask=[1], type_ids=[0]) for s in batch
    ]
    session = MagicMock()
    session.get_outputs.return_value = [
        SimpleNamespace(name="embeddings", shape=["batch", 512])
    ]
    session.run.side_effect = lambda names, data: [
        np.repeat(data["input_ids"], 512, axis=1).astype(np.float32)
    ]
    ort = MagicMock()
    ort.InferenceSession.return_value = session
    factory = MagicMock()
    factory.from_file.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", SimpleNamespace(Tokenizer=factory))
    monkeypatch.setenv("BGE_ONNX_DIR", str(tmp_path))
    embedding._load_model.cache_clear()
    yield tokenizer, session, ort
    embedding._load_model.cache_clear()


def test_onnx_batching_and_order(runtime):
    tokenizer, session, ort = runtime
    model = embedding.load_embedding_model()
    values = model.encode([" AB ", "测", "", "XYZ", "四个字符"], show_progress_bar=True)
    assert values.shape == (5, model.get_sentence_embedding_dimension())
    assert values.dtype == np.float32
    assert values[:, 0].tolist() == [2, 1, 0, 3, 4]
    assert [len(c.args[0]) for c in tokenizer.encode_batch.call_args_list] == [2, 2, 1]
    assert tokenizer.encode_batch.call_args_list[0].args[0] == ["ab", "测"]
    tokenizer.enable_truncation.assert_called_once_with(max_length=512)
    assert session.run.call_count == 3
    assert all(v.dtype == np.int64 for v in session.run.call_args.args[1].values())
    assert ort.InferenceSession.call_args.kwargs["providers"] == [
        "CPUExecutionProvider"
    ]


def test_single_empty_and_invalid_output_mode(runtime):
    _, session, _ = runtime
    model = embedding.load_embedding_model()
    assert model.encode([]).shape == (0, 512)
    session.run.assert_not_called()
    assert model.encode("单条文本", normalize_embeddings=True).shape == (512,)
    with pytest.raises(ValueError, match="NumPy"):
        model.encode("text", convert_to_numpy=False)


def test_concurrent_load_reuses_normalized_model_key(runtime):
    _, _, ort = runtime
    names = [None, "BAAI/bge-small-zh-v1.5"] * 16
    with ThreadPoolExecutor(max_workers=8) as pool:
        models = list(pool.map(embedding.load_embedding_model, names))
    assert all(model is models[0] for model in models)
    ort.InferenceSession.assert_called_once()


def test_wrong_graph_fails_without_silent_fallback(runtime, tmp_path):
    _, session, _ = runtime
    session.get_outputs.return_value = [
        SimpleNamespace(name="embeddings", shape=[1, 128])
    ]
    with pytest.raises(ValueError, match="512"):
        BgeOnnxEncoder(tmp_path)
    with pytest.raises(RuntimeError, match="512"):
        embedding.load_embedding_model()


def test_explicit_other_model_or_empty_config_uses_original_backend(
    runtime, monkeypatch
):
    _, _, ort = runtime
    factory = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=factory),
    )
    monkeypatch.setattr(embedding, "_get_local_cache_path", lambda name: None)
    embedding.load_embedding_model("other/model")
    factory.assert_called_once_with("other/model", device="cpu")
    monkeypatch.setenv("BGE_ONNX_DIR", "")
    embedding.load_embedding_model()
    factory.assert_called_with("BAAI/bge-small-zh-v1.5", device="cpu")
    ort.InferenceSession.assert_not_called()
