"""管理员评测与私有题集。只接收声明式题目和版本标识，不接收任意路径、命令或模型配置。"""

from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from mediZJ.api.auth import require_admin
from mediZJ.eval.archive import SCHEMA
from mediZJ.eval.report import markdown
from mediZJ.api.services.evaluation_datasets import (
    MAX_BYTES,
    MAX_CASES,
    DatasetError,
    documents,
    get_dataset,
    save_dataset,
)
from mediZJ.api.services.evaluation_import import decode, parse_upload, template
from mediZJ.api.services.evaluation_jobs import (
    BusyError,
    get_report,
    job_dir,
    jobs,
    list_jobs,
)


def _private(response: Response) -> None:
    response.headers["Cache-Control"] = "private, no-store"


def _action(x_medicalmind_evaluation: str = Header("")) -> None:
    if x_medicalmind_evaluation != "1":
        raise HTTPException(403, "请在评测中心操作")


router = APIRouter(
    prefix="/api/evaluations",
    tags=["evaluations"],
    dependencies=[Depends(require_admin), Depends(_private)],
)


class StartEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["full", "quick", "replay"]
    source_id: str | None = None
    dataset_id: str | None = None


@router.get("")
def overview() -> dict:
    return list_jobs()


@router.post("", status_code=202, dependencies=[Depends(_action)])
async def start(payload: StartEvaluation) -> dict:
    try:
        return await jobs.start(payload.kind, payload.source_id, payload.dataset_id)
    except BusyError:
        raise HTTPException(409, "已有评测运行中，请等待结束")
    except ValueError:
        raise HTTPException(422, "请检查评测类型和来源")
    except FileNotFoundError:
        raise HTTPException(404, "评测环境、所选题集或来源快照不可用")
    except (RuntimeError, OSError):
        raise HTTPException(503, "评测环境未就绪，请检查模型和评测配置")


async def _bounded_body(request: Request) -> bytes:
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "题集文件不能超过 1 MiB")
        buf.extend(chunk)
    return bytes(buf)


@router.get("/datasets/resources")
def resources() -> dict:
    return {"documents": documents(), "max_bytes": MAX_BYTES, "max_cases": MAX_CASES}


@router.get("/datasets/template/{format}")
def download_template(format: Literal["csv", "json"]) -> Response:
    return Response(
        template(format),
        media_type="text/csv" if format == "csv" else "application/json",
        headers={
            "Content-Disposition": f'attachment; filename="MedicalMind-template.{format}"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/datasets/parse", dependencies=[Depends(_action)])
async def parse_dataset(request: Request, format: Literal["csv", "json"]) -> dict:
    try:
        return await run_in_threadpool(
            parse_upload, await _bounded_body(request), format
        )
    except DatasetError as exc:
        raise HTTPException(422, str(exc))
    except (ValueError, RecursionError, OverflowError):
        raise HTTPException(422, "题集内容无效，请参考模板")


@router.post("/datasets", status_code=201, dependencies=[Depends(_action)])
async def create_dataset(request: Request) -> dict:
    try:
        data = decode(await _bounded_body(request))
        if not isinstance(data, dict) or set(data) != {"name", "cases"}:
            raise DatasetError("需填写题集名称和题目")
        return await run_in_threadpool(save_dataset, data["name"], data["cases"])
    except DatasetError as exc:
        raise HTTPException(422, str(exc))
    except (ValueError, RecursionError, OverflowError):
        raise HTTPException(422, "题集内容无效，请参考模板")
    except OSError:
        raise HTTPException(503, "题集暂时无法保存")


@router.get("/datasets/{dataset_id}")
def dataset_detail(dataset_id: str) -> dict:
    try:
        return get_dataset(dataset_id)
    except (OSError, ValueError):
        raise HTTPException(404, "题集不存在或已损坏")


@router.post("/{run_id}/cancel", dependencies=[Depends(_action)])
async def cancel(run_id: str) -> dict:
    try:
        await jobs.cancel(run_id)
    except FileNotFoundError:
        raise HTTPException(409, "任务已结束或不在当前服务中运行")
    return {"state": "cancelled"}


@router.get("/{run_id}")
def report(run_id: str) -> dict:
    try:
        return get_report(run_id)
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(404, "报告不存在或尚未生成")


@router.get("/{run_id}/download")
def download(run_id: str, format: Literal["md", "json"] = "md") -> Response:
    headers = {
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": f'attachment; filename="MedicalMind-{run_id}.{format}"',
    }
    try:
        data = get_report(run_id)
        path = job_dir(run_id) / f"report.{format}"
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError
        if data.get("schema_version") != SCHEMA:
            return FileResponse(path, headers=headers)
        if format == "json":
            return JSONResponse(data, headers=headers)
        return Response(markdown(data), media_type="text/markdown", headers=headers)
    except (OSError, ValueError, KeyError, TypeError):
        raise HTTPException(404, "报告不可用")
