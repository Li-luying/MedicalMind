"""检索的独立回归检查。只读项目内人工构造的样本，不连接线上数据库或 LLM。"""

import json
from collections import Counter
from pathlib import Path
from statistics import fmean
from time import perf_counter

from mediZJ.eval.datasets import fingerprint
from mediZJ.eval.helpers import temporary_knowledge_base


def main() -> None:
    source = (
        Path(__file__).resolve().parents[1] / "tests/fixtures/retrieval_controls.json"
    )
    cases = json.loads(source.read_text(encoding="utf-8"))
    details = []
    with temporary_knowledge_base() as (kb, metadata):
        known = set(metadata["doc_ids"])
        if any("doc_id" in case and case["doc_id"] not in known for case in cases):
            raise ValueError("回归集文档不存在")
        from mediZJ.knowledge.milvus_kb import _DEFAULT_MIN_RELEVANCE

        for i, case in enumerate(cases, 1):
            started = perf_counter()
            docs = kb.search(case["query"], top_k=5)
            elapsed = perf_counter() - started
            ids = list(dict.fromkeys(row["metadata"]["doc_id"] for row in docs))
            details.append(
                {
                    "case": i,
                    "kind": case["kind"],
                    "ids": ids,
                    "success": case["doc_id"] in ids if "doc_id" in case else not ids,
                    "latency_ms": round(elapsed * 1000, 2),
                }
            )
    stats = {}
    for kind, total in Counter(row["kind"] for row in details).items():
        group = [row for row in details if row["kind"] == kind]
        stats[kind] = {
            "passed": sum(bool(row["success"]) for row in group),
            "total": total,
        }
    print(
        json.dumps(
            {
                "dataset_sha256": fingerprint(cases),
                "corpus_sha256": metadata["corpus_sha256"],
                "top_k": 5,
                "min_relevance": _DEFAULT_MIN_RELEVANCE,
                "results": stats,
                "mean_ms": round(fmean(row["latency_ms"] for row in details), 2),
                "details": details,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
