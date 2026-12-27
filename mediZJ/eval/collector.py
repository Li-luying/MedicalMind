"""仅在独立子进程采集真实预测。外部通知、网页查询和真实用户记忆均不参与。"""

import asyncio
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .archive import read_json, save_snapshot, utc_now, write_private
from .datasets import Record, fingerprint, load_cases

MODEL_VARS = (
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL_NAME",
    "LLM_TEMPERATURE",
    "LLM_REASONING_EFFORT",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT",
    "EVAL_JUDGE_MODEL_NAME",
    "BGE_ONNX_DIR",
    "KB_MIN_RELEVANCE",
)


def configure() -> None:
    from loguru import logger

    logger.remove()
    os.environ.update(
        {
            "PYTHON_DOTENV_DISABLED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "ONLINE_SEARCH_ENABLED": "false",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
            "LANGGRAPH_STRICT_MSGPACK": "true",
            "MEM0_API_KEY": "",
        }
    )


async def collect(directory: Path, settings: Record, data: Path) -> None:
    from .evaluators.multiturn_eval import collect_multiturn
    from .evaluators.retrieval_eval import collect_retrieval
    from .evaluators.routing_eval import collect_routing
    from .helpers import isolated_coordinator, temporary_knowledge_base

    cases = {
        metric: load_cases(metric, data, settings["limit"])
        for metric in settings["metrics"]
    }
    predictions: Record = {}
    total, offset = sum(map(len, cases.values())), 0
    start = time.monotonic()
    settings.update(collected_at=utc_now(), durations={})
    args = {"concurrency": settings["concurrency"], "timeout": settings["timeout"]}
    with ExitStack() as stack:
        coord: Any = None
        judge: Any = None
        if set(cases) & {"routing", "multiturn"}:
            from mediZJ.core.llm_client import LLMClient
            from mediZJ.core.prompt_loader import PromptLoader
            from mediZJ.swarm.lead_agent import ROUTING_TEMPERATURE

            client = LLMClient()
            if settings.get("effort"):
                client = client.with_reasoning_effort(settings["effort"])
            settings.update(
                model=client.model_name,
                effort=client.reasoning_effort or "default",
                temperature=client.temperature,
                routing_temperature=ROUTING_TEMPERATURE,
                routing_repair_sha256=fingerprint(
                    PromptLoader.load("swarm/assessment_retry.j2")
                ),
                answer_repair_sha256=fingerprint(
                    PromptLoader.load("lgraph/repair_tool_output.j2")
                ),
                routing_prompt_sha256=fingerprint(
                    [
                        PromptLoader.load("swarm/lead_system.j2"),
                        (
                            Path(__file__).resolve().parents[1]
                            / "prompt/swarm/assessment_user.j2"
                        ).read_text(encoding="utf-8"),
                    ]
                ),
            )
            coord = stack.enter_context(
                isolated_coordinator(client, with_knowledge=False)
            )
            if "multiturn" in cases:
                judge = LLMClient(
                    model_name=os.getenv("EVAL_JUDGE_MODEL_NAME") or client.model_name
                ).with_reasoning_effort("none")
                settings.update(judge_model=judge.model_name, judge_effort="none")

        kb: Any = None
        for metric, samples in cases.items():
            t0 = time.monotonic()

            def progress(count: int, size: int) -> None:
                write_private(
                    directory / "progress.json",
                    {
                        "stage": metric,
                        "current": count,
                        "size": size,
                        "done": offset + count,
                        "total": total,
                    },
                )

            progress(0, len(samples))
            if metric in ("retrieval", "multiturn") and kb is None:
                kb, metadata = stack.enter_context(temporary_knowledge_base())
                doc_ids = set(metadata.pop("doc_ids"))
                if any(
                    set(c["expected_doc_ids"]) - doc_ids
                    for c in cases.get("retrieval", [])
                ):
                    raise ValueError("标注文档不在评测知识库中")
                settings["knowledge"] = metadata
            if metric == "routing":
                result = await collect_routing(
                    samples, coord, runs=settings["runs"], progress=progress, **args
                )
            elif metric == "retrieval":
                # Milvus Lite 依次执行，调用与在线服务相同的 search()。
                result = collect_retrieval(
                    samples, kb, top_k=settings["top_k"], progress=progress
                )
            else:
                result = await collect_multiturn(
                    samples,
                    coord,
                    judge=judge,
                    audit_percent=settings["audit_percent"],
                    progress=progress,
                    **args,
                )
            offset += len(samples)
            settings["durations"][metric] = round(time.monotonic() - t0, 2)
            predictions[metric] = result
            settings["duration"] = round(time.monotonic() - start, 2)
            # 只保留已完成的指标；未完成任务不能冒充全量通过。
            save_snapshot(
                directory / "predictions.json",
                {**settings, "metrics": list(predictions)},
                cases,
                predictions,
            )


async def main(directory: Path, data: Path) -> None:
    configure()
    settings = read_json(directory / "settings.json")
    try:
        await collect(directory, settings, data)
    finally:
        if "mediZJ.core.llm_client" in sys.modules:
            from mediZJ.core.llm_client import close_shared_llm_clients

            await close_shared_llm_clients()


if __name__ == "__main__":
    try:
        asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
    except Exception as exc:
        print(f"collect_error={type(exc).__name__}", file=sys.stderr)
        sys.exit(2)
