"""管理员离线任务。独立进程、跨 worker 文件锁、私有预测文件。"""

import asyncio
import fcntl
import os
import signal
import sys
from pathlib import Path
from typing import BinaryIO

from mediZJ.eval.archive import (
    RUN_ID,
    SCHEMA,
    new_id,
    read_json,
    results_root,
    utc_now,
    write_private,
)
from mediZJ.eval.config import CORE_METRICS, metric_status
from mediZJ.eval.datasets import Record
from .evaluation_datasets import BUILTIN, get_dataset, list_datasets
from mediZJ.eval.runner import PROJECT, _child_env, scoring_command


class BusyError(Exception):
    pass


def job_dir(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise FileNotFoundError
    path = results_root() / run_id
    if path.is_symlink() or not path.is_dir():
        raise FileNotFoundError
    return path


def _lock() -> BinaryIO:
    root = results_root()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    handle = (root / ".evaluation.lock").open("a+b")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise BusyError from exc
    return handle


def _result_state(path: Path) -> str:
    if (path / "report.json").is_file() and (path / "report.md").is_file():
        try:
            report = read_json(path / "report.json")
            if report.get("run_id") == path.name and report.get("results"):
                return "completed" if report.get("complete") else "partial"
        except (OSError, ValueError):
            pass
    return "failed"


def _transition(path: Path, status: Record, state: str) -> Record:
    final = {**status, "state": state, "ended_at": utc_now()}
    if state == "failed":
        # 错误响应不透传模型内容、命令行、服务路径或异常堆栈。
        stage = "setup"
        try:
            stage = read_json(path / "progress.json")["stage"]
        except (OSError, ValueError, KeyError):
            pass
        final["failed_stage"] = (
            stage if stage in (*CORE_METRICS, "scoring") else "setup"
        )
    if state in ("completed", "partial"):
        report = read_json(path / "report.json")
        final["scores"] = {k: v["score"] for k, v in report["results"].items()}
    write_private(path / "status.json", final)
    return final


def _read_status(path: Path) -> Record:
    status = read_json(path / "status.json")
    if status.get("run_id") != path.name:
        raise ValueError("任务与目录不匹配")
    if status.get("state") == "running":
        if (path / "progress.json").is_file():
            status["progress"] = read_json(path / "progress.json")
    return status


def _recover_locked() -> None:
    """只在成功取得独占锁时修复因重启遗留的运行中标记。"""
    pointer = results_root() / ".current.json"
    if pointer.is_file():
        path = results_root() / str(read_json(pointer).get("run_id"))
        if (
            RUN_ID.fullmatch(path.name)
            and path.parent == results_root()
            and not path.is_symlink()
            and (path / "status.json").is_file()
        ):
            status = read_json(path / "status.json")
            if status.get("state") == "running":
                _transition(path, status, _result_state(path))
        pointer.unlink()


def get_report(run_id: str) -> Record:
    path = job_dir(run_id)
    status = _read_status(path)
    if status["state"] not in ("completed", "partial"):
        raise FileNotFoundError
    report = read_json(path / "report.json")
    # 只更新内存中的比较结果。旧报告和下载使用同一目标，保留磁盘原件。
    if report.get("schema_version") == SCHEMA:
        results = report["results"]
        for name, result in results.items():
            result.update(
                metric_status(
                    name,
                    result["score"],
                    result["errors"] + result.get("channel_errors", 0),
                    mode_accuracy=result.get("mode_accuracy"),
                )
            )
        report["targets_met"] = all(r["target_met"] for r in results.values())
    return report


def list_jobs() -> Record:
    active: Record | None = None
    busy = False
    try:
        with _lock():
            _recover_locked()
    except BusyError:
        busy = True
    items = []
    paths = [
        path
        for path in results_root().iterdir()
        if RUN_ID.fullmatch(path.name)
        and not path.is_symlink()
        and (path / "status.json").is_file()
    ]
    # 后缀随机，不能用其大小判定同一秒内两次任务的先后。
    for path in sorted(
        paths, key=lambda p: (p.name[:16], p.stat().st_mtime_ns), reverse=True
    ):
        try:
            row = _read_status(path)
            if row["state"] == "running":
                active = row
            if row["state"] in ("completed", "partial"):
                if "scores" not in row:
                    report = read_json(path / "report.json")
                    row["scores"] = {
                        k: v["score"] for k, v in report["results"].items()
                    }
                source = path / "predictions.json"
                row["replayable"] = source.is_file() and not source.is_symlink()
            items.append(row)
        except (OSError, ValueError, KeyError):
            continue
        if len(items) >= 40:
            break
    datasets = list_datasets()
    return {
        "items": items,
        "active": active,
        "busy": busy or active is not None,
        "counts": datasets[0]["counts"],
        "datasets": datasets,
    }


def _arguments(
    kind: str, source_id: str | None, path: Path, metrics: list[str]
) -> list[str]:
    cmd = [sys.executable, "-B", "-m", "mediZJ.eval.runner", "--job-dir", str(path)]
    if kind == "replay":
        if not source_id:
            raise ValueError("缺少来源")
        get_report(source_id)
        source = job_dir(source_id) / "predictions.json"
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError
        return [*cmd, "--predictions", str(source)]
    if kind not in ("full", "quick") or source_id is not None:
        raise ValueError("无效的评测请求")
    return [
        *cmd,
        "--metrics",
        ",".join(metrics),
        "--dataset-dir",
        str(path / "dataset"),
        "--concurrency",
        "1",
        *(["--limit", "1"] if kind == "quick" else []),
    ]


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        await asyncio.wait_for(process.wait(), 6)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()
    except ProcessLookupError:
        pass


class EvaluationJobs:
    def __init__(self) -> None:
        self._monitor: asyncio.Task[None] | None = None
        self._run_id: str | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._cancelled = False

    async def start(
        self, kind: str, source_id: str | None = None, dataset_id: str | None = None
    ) -> Record:
        guard = _lock()
        try:
            _recover_locked()
            scoring_command()
            path = results_root() / new_id()
            if kind == "replay" and dataset_id is not None:
                raise ValueError("复算不能修改题集")
            dataset = (
                get_dataset(dataset_id if dataset_id is not None else BUILTIN)
                if kind != "replay"
                else None
            )
            metrics = [m for m in CORE_METRICS if dataset and dataset["counts"][m]]
            args = _arguments(kind, source_id, path, metrics)
            env = _child_env(inference=kind != "replay")
            if metrics == ["retrieval"]:
                env = {k: v for k, v in env.items() if not k.startswith("LLM_")}
            if set(metrics) - {"retrieval"} and not (
                env.get("LLM_API_KEY") and env.get("LLM_BASE_URL")
            ):
                raise RuntimeError("模型配置不完整")
            env["MEDIZJ_EVAL_DIR"] = str(results_root())
            path.mkdir(mode=0o700)
            row: Record = {
                "run_id": path.name,
                "kind": kind,
                "state": "running",
                "started_at": utc_now(),
                "source_id": source_id,
            }
            if dataset:
                row.update(
                    dataset_id=dataset["id"],
                    dataset_name=dataset["name"],
                    dataset_sha256=dataset["sha256"],
                )
                data = path / "dataset"
                data.mkdir(mode=0o700)
                for metric in metrics:
                    write_private(
                        data / f"{metric}_cases.json", dataset["cases"][metric]
                    )
            elif source_id:
                original = _read_status(job_dir(source_id))
                for key in ("dataset_id", "dataset_name", "dataset_sha256"):
                    if key in original:
                        row[key] = original[key]
            write_private(path / "status.json", row)
            write_private(results_root() / ".current.json", {"run_id": path.name})
            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    cwd=PROJECT,
                    env=env,
                    start_new_session=True,
                    pass_fds=(guard.fileno(),),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except BaseException:
                _transition(path, row, "failed")
                (results_root() / ".current.json").unlink(missing_ok=True)
                raise
            self._run_id, self._process, self._cancelled = path.name, proc, False
            self._monitor = asyncio.create_task(self._watch(proc, path, row, guard))
            return row
        except BaseException:
            guard.close()
            raise

    async def _watch(
        self, proc: asyncio.subprocess.Process, path: Path, row: Record, guard: BinaryIO
    ) -> None:
        state = "failed"
        try:
            await asyncio.wait_for(proc.wait(), timeout=4 * 3600)
            if proc.returncode in (0, 2):
                state = _result_state(path)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            await _terminate(proc)
        finally:
            try:
                _transition(path, row, "cancelled" if self._cancelled else state)
                (results_root() / ".current.json").unlink(missing_ok=True)
            finally:
                self._monitor = self._process = self._run_id = None
                guard.close()

    async def cancel(self, run_id: str) -> None:
        if (
            self._run_id != run_id
            or self._process is None
            or self._process.returncode is not None
        ):
            raise FileNotFoundError
        monitor = self._monitor
        self._cancelled = True
        await _terminate(self._process)
        if monitor:
            await monitor

    async def stop(self) -> None:
        if self._run_id and self._process and self._process.returncode is None:
            await self.cancel(self._run_id)
        elif self._monitor:
            await self._monitor


jobs = EvaluationJobs()
