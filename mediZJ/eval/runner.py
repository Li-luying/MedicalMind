"""python -m mediZJ.eval.runner --metrics core  或  --predictions <predictions.json>。"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .archive import load_snapshot, new_id, read_json, results_root, write_private
from .collector import MODEL_VARS
from .config import (
    CORE_METRICS,
    DATA_DIR,
    FUSION_WEIGHTS,
    RETRIEVAL_TOP_K,
    ROUTING_RUNS,
)
from .datasets import Record, load_cases
from .fusion import validate_weights
from .report import LABELS, finish

PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / "eval_runtime"
LEGACY = ("latency", "abtest")


def scoring_command() -> list[str]:
    if (RUNTIME / "vendor").is_dir():
        prefix = [sys.executable, "-I", "-S", "-B"]
    else:
        python = (
            RUNTIME
            / ".venv"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        if not python.is_file():
            raise FileNotFoundError("请先运行 uv sync --project eval_runtime --frozen")
        prefix = [str(python), "-I", "-B"]
    return [*prefix, str(RUNTIME / "score.py")]


def _child_env(*, inference: bool) -> dict[str, str]:
    # 仅采集进程需要 LLM 配置；评分进程不继承服务密钥、代理和用户缓存。
    keys = ["PATH", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR", "TEMP", "TMP"]
    if inference:
        keys.extend(("HOME", "USERPROFILE", "SSL_CERT_FILE", *MODEL_VARS))
    env = {k: os.environ[k] for k in keys if k in os.environ}
    if inference and os.getenv("PYTHON_DOTENV_DISABLED") != "1":
        from dotenv import dotenv_values

        local = dotenv_values(PROJECT / ".env", interpolate=False)
        for key in MODEL_VARS:
            if local.get(key):
                env.setdefault(key, str(local[key]))
    return {
        **env,
        "PYTHON_DOTENV_DISABLED": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }


def score_saved(
    directory: Path,
    data: Path,
    weights: tuple[float, ...],
    mode: str,
    source_id: str | None = None,
) -> Record:
    validate_weights(weights)
    path = directory / "predictions.json"
    snapshot, _ = load_snapshot(path, data)
    write_private(directory / "scoring.json", {"weights": list(weights)})
    write_private(directory / "progress.json", {"stage": "scoring"})
    with TemporaryDirectory(prefix="mm-scoring-") as tmp:
        env = {
            **_child_env(inference=False),
            "HOME": tmp,
            "USERPROFILE": tmp,
            "XDG_CACHE_HOME": tmp,
        }
        subprocess.run(
            [*scoring_command(), str(path), str(data), str(directory)],
            cwd=tmp,
            env=env,
            check=True,
            timeout=300,
        )
    scoring = read_json(directory / "scores.json")
    report = finish(directory, snapshot, scoring, mode, source_id)
    (directory / "scores.json").unlink()
    write_private(directory / "progress.json", {"stage": "complete"})
    return report


def _parse(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MedicalMind 离线评测。真实采集会调用已配置的模型，快照复算无需密钥。"
    )
    p.add_argument(
        "--metrics",
        help="core（默认）、routing,retrieval,multiturn、latency、abtest 或 all",
    )
    p.add_argument("--mode", choices=("collect", "replay"))
    p.add_argument(
        "--predictions", type=Path, help="已有私有快照，自动进入离线复算模式"
    )
    p.add_argument(
        "--dataset-dir", type=Path, help="题集目录。复算默认读取原任务冻结的题集"
    )
    p.add_argument("--output-dir", type=Path, default=results_root())
    p.add_argument("--job-dir", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--concurrency", type=int, default=2, help="并行样本数，1 到 6")
    p.add_argument(
        "--timeout", type=int, default=240, help="单次路由、回答或评审的超时秒数"
    )
    p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh"))
    p.add_argument("--top-k", type=int)
    p.add_argument("--runs", type=int)
    p.add_argument("--limit", type=int, help="快速验证，取每项前 N 例")
    p.add_argument(
        "--audit-percent", type=int, help="确定性抽检规则通过轮次的百分比，默认 20"
    )
    p.add_argument(
        "--weights",
        default=",".join(map(str, FUSION_WEIGHTS)),
        help="仅诊断排名的向量、BM25、实体系数",
    )
    p.add_argument("--strict", action="store_true", help="有指标未达到目标时退出码为 1")
    p.add_argument("--score-abtest", action="store_true", help="计算已有盲评文件")
    args = p.parse_args(argv)
    if (
        args.mode == "collect"
        and args.predictions
        or args.mode == "replay"
        and not args.predictions
    ):
        p.error("复算必须提供快照，采集不能使用已有快照")
    if args.predictions and any(
        v is not None
        for v in (
            args.runs,
            args.top_k,
            args.effort,
            args.limit,
            args.audit_percent,
            args.metrics,
        )
    ):
        p.error("复算沿用快照的题集、次数、模型、抽检比例和 K，只允许调整诊断权重")
    args.mode = "replay" if args.predictions else "collect"
    if args.score_abtest and (args.predictions or args.metrics):
        p.error("--score-abtest 须独立运行")
    names = args.metrics or "core"
    metrics = {"core": CORE_METRICS, "all": (*CORE_METRICS, *LEGACY)}.get(names)
    args.metrics = list(metrics or (x.strip() for x in names.split(",")))
    if len(set(args.metrics)) != len(args.metrics) or set(args.metrics) - set(
        CORE_METRICS + LEGACY
    ):
        p.error("指标名称重复或未知")
    args.runs = ROUTING_RUNS if args.runs is None else args.runs
    args.top_k = RETRIEVAL_TOP_K if args.top_k is None else args.top_k
    args.audit_percent = 20 if args.audit_percent is None else args.audit_percent
    for name, lower, upper in (
        ("concurrency", 1, 6),
        ("timeout", 1, 900),
        ("runs", 1, 11),
        ("top_k", 1, 100),
        ("limit", 1, 100000),
        ("audit_percent", 0, 100),
    ):
        value = getattr(args, name)
        if value is not None and not lower <= value <= upper:
            p.error(f"{name} 应介于 {lower} 和 {upper} 之间")
    try:
        args.weights = tuple(float(x) for x in args.weights.split(","))
        validate_weights(args.weights)
    except ValueError:
        p.error("无效的融合权重")
    return args


def _core(args: argparse.Namespace, metrics: list[str], directory: Path) -> Record:
    data = directory / "dataset"
    source = args.dataset_dir or Path(DATA_DIR)
    source_id = None
    scoring_command()  # 在任何付费推理之前检查独立环境。
    if args.predictions:
        frozen = args.predictions.parent / "dataset"
        if args.dataset_dir is None and frozen.is_dir():
            source = frozen
        if source.is_symlink():
            raise ValueError("快照题集目录不允许为链接")
        snapshot, cases = load_snapshot(args.predictions, source)
        source_id = args.predictions.parent.name
        write_private(directory / "predictions.json", snapshot)
    else:
        cases = {metric: load_cases(metric, source, args.limit) for metric in metrics}
    # 按任务保留实际使用的题目。后续编辑内置题集或另存为新版本均不改变这次的分母。
    if data.is_symlink():
        raise ValueError("任务题集目录不允许为链接")
    data.mkdir(mode=0o700, exist_ok=True)
    for metric, rows in cases.items():
        write_private(data / f"{metric}_cases.json", rows)
    if not args.predictions:
        env = _child_env(inference=True)
        if metrics == ["retrieval"]:
            env = {k: v for k, v in env.items() if not k.startswith("LLM_")}
        if set(metrics) - {"retrieval"} and not (
            env.get("LLM_API_KEY") and env.get("LLM_BASE_URL")
        ):
            raise ValueError("尚未配置模型密钥或地址")
        settings = {
            k: getattr(args, k)
            for k in (
                "runs",
                "top_k",
                "limit",
                "concurrency",
                "audit_percent",
                "timeout",
                "effort",
            )
        }
        settings["metrics"] = metrics
        if args.job_dir and (directory / "status.json").is_file():
            metadata = read_json(directory / "status.json")
            for field in ("dataset_id", "dataset_name", "dataset_sha256"):
                if field in metadata:
                    settings[field] = metadata[field]
        write_private(directory / "settings.json", settings)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "mediZJ.eval.collector",
                str(directory),
                str(data),
            ],
            cwd=PROJECT,
            env=env,
            check=True,
        )
    return score_saved(directory, data, args.weights, args.mode, source_id)


async def _legacy(metrics: list[str]) -> Record:
    """保留原有手工盲评和延迟入口，核心三项从不走这条分支。"""
    from .evaluators.abtest_eval import run_abtest_eval
    from .evaluators.latency_eval import run_latency_eval
    from .helpers import isolated_coordinator
    from mediZJ.core.llm_client import close_shared_llm_clients

    results = {}
    try:
        with isolated_coordinator() as coordinator:
            for metric in metrics:
                evaluate = run_latency_eval if metric == "latency" else run_abtest_eval
                results[metric] = await evaluate(coordinator)
    finally:
        await close_shared_llm_clients()
    return results


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    if args.score_abtest:
        from .evaluators.abtest_eval import compute_abtest_scores

        print(
            json.dumps(
                asyncio.run(compute_abtest_scores()), ensure_ascii=False, indent=2
            )
        )
        return 0
    directory = (args.job_dir or args.output_dir / new_id()).resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=bool(args.job_dir))
    if any(
        (directory / name).exists()
        for name in ("settings.json", "predictions.json", "report.json")
    ):
        raise FileExistsError("结果目录已使用")
    print(f"评测目录 {directory}", flush=True)
    core = [m for m in args.metrics if m in CORE_METRICS]
    legacy = [m for m in args.metrics if m in LEGACY]
    exit_code = 0
    if core:
        report = _core(args, core, directory)
        for name, result in report["results"].items():
            print(
                f"{LABELS[name]} {result['score']:.2%}，参考目标 {result['threshold']:.1%}"
            )
        print(f"评测报告 {directory / 'report.md'}")
        if not report["complete"]:
            exit_code = 2
        elif args.strict and not report["targets_met"]:
            exit_code = 1
    if legacy:
        for key, value in _child_env(inference=True).items():
            os.environ.setdefault(key, value)
        write_private(directory / "extra.json", asyncio.run(_legacy(legacy)))
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"评测未完成 {exc}", file=sys.stderr)
        sys.exit(2)
