"""只读快照评分进程。独立于服务和模型依赖，不接收密钥、用户资料或 URL。"""

# 在引入第三方评分器之前设置隔离路径和联网保护。
# ruff: noqa: E402

import json
import math
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _offline(event: str, args: tuple[Any, ...]) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise PermissionError("评分进程不允许网络访问")


if __name__ == "__main__":
    sys.addaudithook(_offline)
    sys.path.insert(0, str(ROOT))
    # 无 pip 的部署环境使用同一锁文件预先安装的独立库目录。
    vendor = Path(__file__).parent / "vendor"
    if vendor.is_dir():
        sys.path.insert(0, str(vendor))

import ir_measures as ir
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import (
    Score,
    Scorer,
    Target,
    majority_score,
    mean,
    pass_k,
    scorer,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from mediZJ.eval.archive import load_snapshot, read_json, write_private
from mediZJ.eval.datasets import Record
from mediZJ.eval.evaluators.multiturn_eval import score_multiturn
from mediZJ.eval.evaluators.retrieval_eval import score_retrieval
from mediZJ.eval.evaluators.routing_eval import score_routing


def _route_key(mode: str, agents: list[str]) -> str:
    return json.dumps([mode, sorted(set(agents))], separators=(",", ":"))


def _routing(cases: list[Record], pred: Record) -> list[Sample]:
    """把整个路由编码成单个类别，不能对 Agent 列表逐个位置投票。"""
    samples = []
    for case in cases:
        key = _route_key(case["expected_mode"], case["expected_agents"])
        votes = [
            None
            if row.get("error") or row.get("mode") == "error"
            else _route_key(row["mode"], row["agents"])
            for row in pred[case["id"]]
        ]
        samples.append(Sample(id=case["id"], input=json.dumps(votes), target=key))
    return samples


def _retrieval(results: Record) -> list[Sample]:
    """由 ir_measures 按文档评测。用负名次编码确定的顺序，防止同分文档再次重排。"""
    k = results["top_k"]
    docs = results["details"]
    qrels = {row["case_id"]: dict.fromkeys(row["expected_doc_ids"], 1) for row in docs}
    run = {
        row["case_id"]: {
            doc: -float(rank) for rank, doc in enumerate(row["retrieved_doc_ids"], 1)
        }
        for row in docs
    }
    names = {
        ir.R @ k: "recall",
        ir.P @ k: "precision",
        ir.RR @ k: "mrr",
        ir.nDCG @ k: "ndcg",
    }
    per_query: dict[str, dict[str, float]] = {qid: {} for qid in qrels}
    for measure in ir.iter_calc(list(names), qrels, run):
        per_query[measure.query_id][names[measure.measure]] = measure.value
    samples = []
    for row in docs:
        values = per_query[row["case_id"]]
        for name in ("recall", "precision", "mrr"):
            _same(row["metrics"][name], values[name])
        row["metrics"].update(values)
        samples.append(Sample(id=row["case_id"], input=json.dumps(values)))
    return samples


def _multiturn(results: Record) -> list[Sample]:
    samples = []
    for case in results["details"]:
        for turn in case["turn_results"]:
            if not turn["scored"]:
                continue
            if turn["method"] == "keywords":
                flags = [
                    turn["keyword_check"]["hit"],
                    not turn["keyword_check"]["conflict"],
                ]
            elif "judge" in turn:
                judge = turn["judge"]
                flags = [*judge["met"], judge["consistent"], judge["relevant"]]
            else:
                flags = [False]
            samples.append(
                Sample(
                    id=f"{case['case_id']}:{turn['turn_index']}",
                    input=json.dumps(flags),
                )
            )
    return samples


def _same(a: float, b: float) -> None:
    if not math.isclose(a, b, abs_tol=1e-9):
        raise ValueError("领域计分与独立评测框架结果不一致")


@solver
def replay() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # 引擎只接触投票、检索指标和布尔判据；不向 Inspect 日志写入问答原文。
        state.output.completion = str(state.input)
        return state

    return solve


@scorer(metrics={"*": [mean()]})
def medical_score(kind: str) -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        data = json.loads(state.output.completion)
        if kind == "routing":
            voted = majority_score()(
                [Score(value=v if v is not None else math.nan) for v in data]
            )
            correct = [Score(value=int(v == target.text)) for v in data]
            return Score(
                value={
                    "exact": int(voted.value == target.text),
                    "pass_all": float(pass_k(len(data))(correct).value),
                    "consistency": int(data[0] is not None and len(set(data)) == 1),
                }
            )
        if kind == "retrieval":
            return Score(value=data)
        return Score(value={"context": int(all(data))})

    return score


def evaluate(source: Path, data_dir: Path, out: Path) -> None:
    snapshot, data = load_snapshot(source, data_dir)
    settings = snapshot["settings"]
    weights = read_json(out / "scoring.json")["weights"]
    results: Record = {}
    tasks = []
    for name, pred in snapshot["predictions"].items():
        cases = data[name]
        if name == "routing":
            result = score_routing(cases, pred, settings["runs"])
            samples = _routing(cases, pred)
        elif name == "retrieval":
            result = score_retrieval(
                cases, pred, top_k=settings["top_k"], weights=weights
            )
            samples = _retrieval(result)
        else:
            result = score_multiturn(cases, pred, settings["audit_percent"])
            samples = _multiturn(result)
        results[name] = result
        tasks.append(
            Task(
                name=f"medicalmind_{name}",
                dataset=MemoryDataset(samples=samples, name=name),
                solver=replay(),
                scorer=medical_score(name),
                metadata={
                    "snapshot_sha256": snapshot["sha256"],
                    "inference": "recorded",
                },
            )
        )
    # Inspect 要求指定模型适配器。此处禁用模型生成，全部数据由真实采集快照提供。
    logs = inspect_eval(
        tasks,
        model="mockllm/model",
        display="none",
        log_dir=str(out / "inspect"),
        log_format="eval",
        fail_on_error=True,
        max_samples=8,
        max_tasks=1,
        log_samples=True,
    )
    if len(logs) != len(tasks):
        raise RuntimeError("Inspect 任务缺失")
    for log in logs:
        name = log.eval.task.rsplit("_", 1)[-1]
        result = results[name]
        if log.status != "success" or not log.results:
            raise RuntimeError("Inspect 运行未完成")
        values = {s.name: s.metrics["mean"].value for s in log.results.scores}
        if name == "routing":
            _same(values["pass_all"], result["pass_all"])
            _same(values["consistency"], result["consistency"])
            measured = values["exact"]
        elif name == "retrieval":
            result["avg_ndcg"] = values["ndcg"]
            measured = values["recall"]
        else:
            measured = values["context"]
        _same(measured, result["score"])
        result["inspect"] = values
    write_private(
        out / "scores.json",
        {
            "engine": {
                "inspect_ai": version("inspect-ai"),
                "ir_measures": version("ir-measures"),
            },
            "results": results,
        },
    )


if __name__ == "__main__":
    evaluate(*(Path(p) for p in sys.argv[1:4]))
