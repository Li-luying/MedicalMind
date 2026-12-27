"""Export and verify a local BAAI/bge-small-zh-v1.5 snapshot for CPU inference."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from mediZJ.memory.onnx_embedding import BgeOnnxEncoder


class _NormalizedBert(torch.nn.Module):
    """Export the same CLS pooling and normalization used by the BGE snapshot."""

    def __init__(self, bert: torch.nn.Module) -> None:
        super().__init__()
        self.bert = bert

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        # Pass a 4-D additive mask to avoid tracing a fixed sequence length.
        mask = (1.0 - attention_mask[:, None, None, :].float()) * torch.finfo(
            torch.float32
        ).min
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=mask,
            token_type_ids=token_type_ids,
            return_dict=False,
        )[0]
        return torch.nn.functional.normalize(hidden[:, 0, :], dim=1)


@torch.inference_mode()
def export_model(snapshot: Path, output: Path) -> None:
    """Write a new directory only after the offline equivalence check passes."""
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    reference = SentenceTransformer(
        str(snapshot.resolve(strict=True)),
        device="cpu",
        local_files_only=True,
        model_kwargs={"attn_implementation": "eager"},
    ).eval()
    if (
        reference.max_seq_length != 512
        or reference.get_sentence_embedding_dimension() != 512
    ):
        raise ValueError("Expected a BAAI/bge-small-zh-v1.5 snapshot")

    examples = [
        "健康常识",
        "Hello MedicalMind!",
        "  Blood Pressure  ",
        "",
        "你好" * 350,
    ]
    names = ["input_ids", "attention_mask", "token_type_ids"]
    axes = {name: {0: "batch", 1: "sequence"} for name in names}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        target = Path(staging) / "bge"
        target.mkdir()
        reference.tokenizer.backend_tokenizer.save(str(target / "tokenizer.json"))
        tokens = reference.tokenize(examples[:2])
        torch.onnx.export(
            _NormalizedBert(reference[0].auto_model).eval(),
            tuple(tokens[name] for name in names),
            str(target / "model.onnx"),
            input_names=names,
            output_names=["embeddings"],
            dynamic_axes={**axes, "embeddings": {0: "batch"}},
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
        expected = reference.encode(examples, batch_size=2, show_progress_bar=False)
        actual = BgeOnnxEncoder(target).encode(examples)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        print(
            f"Verified {len(examples)} embeddings, max error {np.abs(actual - expected).max():.3g}"
        )
        target.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", type=Path, help="Local BGE snapshot with model.safetensors"
    )
    parser.add_argument(
        "output", type=Path, help="New directory outside the repository"
    )
    args = parser.parse_args()
    export_model(args.snapshot, args.output)
