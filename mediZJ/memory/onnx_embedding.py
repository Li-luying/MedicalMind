"""Run the exported BGE-small-zh-v1.5 encoder on low-memory CPU hosts."""

import threading
from pathlib import Path

import numpy as np


class BgeOnnxEncoder:
    """The exported graph includes CLS pooling and L2 normalization."""

    def __init__(self, directory: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=512)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self._session = ort.InferenceSession(
            str(directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        output = self._session.get_outputs()[0]
        if (
            output.name != "embeddings"
            or len(output.shape) != 2
            or output.shape[1] != 512
        ):
            raise ValueError("Expected normalized BGE embeddings of shape (batch, 512)")
        self._lock = threading.Lock()

    def get_sentence_embedding_dimension(self) -> int:
        return 512

    def encode(
        self,
        sentences: list[str] | str,
        *,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        """Match the project's SentenceTransformer calls while bounding peak memory."""
        if not convert_to_numpy:
            raise ValueError("The ONNX encoder returns NumPy embeddings only")
        texts = [sentences] if isinstance(sentences, str) else sentences
        result = np.empty((len(texts), 512), dtype=np.float32)
        for start in range(0, len(texts), 2):
            batch = [s.strip().lower() for s in texts[start : start + 2]]
            with self._lock:
                tokens = self._tokenizer.encode_batch(batch)
                inputs = {
                    "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                    "attention_mask": np.asarray(
                        [t.attention_mask for t in tokens], dtype=np.int64
                    ),
                    "token_type_ids": np.asarray(
                        [t.type_ids for t in tokens], dtype=np.int64
                    ),
                }
                result[start : start + len(batch)] = self._session.run(
                    ["embeddings"], inputs
                )[0]
        return result[0] if isinstance(sentences, str) else result
