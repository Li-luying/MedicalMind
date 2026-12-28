"""FastAPI 应用入口"""
import asyncio
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from loguru import logger
from fastapi import Depends, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.responses import JSONResponse

from mediZJ.api.auth import COOKIE_NAME, get_auth_service, get_current_user
from mediZJ.api.routers import (
    auth,
    chat,
    dashboard,
    evaluations,
    evolution,
    knowledge,
    personal,
    qq_bot,
    reports,
    sessions,
    tasks,
    traces,
    triage,
)
from mediZJ.api.services.image_upload_service import ImageUploadService


def _protect_group_log(record) -> None:
    """在所有 Loguru 输出前处理，含异步图节点和 to_thread 中的知识库日志。"""
    if record["extra"].get("qq_private"):
        record["message"] = "QQ 临时请求（不记录内容）"
        record["exception"] = None
        record["extra"] = {}


logger.configure(patcher=_protect_group_log)

# 文件日志配置（始终相对于项目根目录）
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
log_dir = _PROJECT_ROOT / "logs"
log_dir.mkdir(exist_ok=True)
logger.add(
    log_dir / "app_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="30 days",
    encoding="utf-8",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} | {message}",
)


def _warm_chat_models() -> None:
    """仅预热已在服务器上安装的本地 ONNX 与已有知识库，不下载或新建库。"""
    from mediZJ.memory.embedding import load_embedding_model

    try:
        load_embedding_model()
        if (_PROJECT_ROOT / "mediZJ/knowledge/data/milvus_lite.db").is_file():
            from mediZJ.knowledge.milvus_kb import MedicalKnowledgeBase
            MedicalKnowledgeBase()
    except Exception as exc:
        logger.warning("预热失败，将在使用时重试 ({})", type(exc).__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from mediZJ.core.llm_client import close_shared_llm_clients
    from mediZJ.memory.long_term import clear_mem0_clients
    from mediZJ.swarm.swarm_coordinator import shutdown_memory_saves

    # 后进先出。即使其中一个清理步骤失败，也先回收使用模型的任务再关连接池。
    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(close_shared_llm_clients)
        cleanup.callback(clear_mem0_clients)
        cleanup.push_async_callback(stop_evolution_worker)
        cleanup.push_async_callback(stop_memory_compression)
        cleanup.push_async_callback(shutdown_memory_saves)
        cleanup.push_async_callback(qq_bot.bot.stop)
        cleanup.push_async_callback(evaluations.jobs.stop)
        if os.getenv("BGE_ONNX_DIR") and os.getenv("EMBEDDING_MODEL_NAME", "") in (
            "", "BAAI/bge-small-zh-v1.5",
        ):
            await asyncio.to_thread(_warm_chat_models)
        await start_evolution_worker()
        yield


app = FastAPI(
    lifespan=lifespan,
    openapi_url=None, docs_url=None, redoc_url=None,
    title="MediZJ Agent Swarm API",
    description="多智能体医疗助手系统 API",
    version="0.1.0",
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc: RequestValidationError):
    """登录请求校验失败时不回显请求体中的凭据。"""
    if request.url.path == "/api/auth/login":
        return JSONResponse(status_code=422, content={"detail": "请填写有效的账号和密码"})
    return JSONResponse(status_code=422, content={"detail": "请求参数无效，请检查输入内容"})


@app.middleware("http")
async def authenticate_request(request, call_next):
    """解析登录 Cookie，并保护全部业务 API。"""

    token = request.cookies.get(COOKIE_NAME)
    request.state.user = get_auth_service().authenticate(token)

    public_paths = {
        "/",
        "/api/auth/login",
        "/api/auth/logout",
    }
    is_public = request.url.path in public_paths or (
        request.method == "POST" and request.url.path == "/api/qq-bot/webhook"
    )
    if (
        request.method != "OPTIONS"
        and (
            request.url.path.startswith("/api/")
            or request.url.path.startswith("/uploads/")
        )
        and not is_public
        and request.state.user is None
    ):
        return JSONResponse(status_code=401, content={"detail": "请先登录"})
    return await call_next(request)

# 注册路由
app.include_router(auth.router)
app.include_router(qq_bot.router)
app.include_router(chat.router)
app.include_router(knowledge.router)
app.include_router(sessions.router)
app.include_router(dashboard.router)
app.include_router(evaluations.router)
app.include_router(personal.router)
app.include_router(tasks.router)
app.include_router(triage.router)
app.include_router(reports.router)
app.include_router(traces.router)
app.include_router(evolution.router)


async def start_evolution_worker():
    """启动不阻塞主对话的自进化评审工作器。"""
    from mediZJ.evolution import EvolutionService

    await EvolutionService().start()
    from mediZJ.api.services.report_service import ReportService
    from mediZJ.api.services.task_service import TaskService

    ReportService().recover_stale()
    TaskService().recover_expired()
    ImageUploadService().cleanup_expired()


async def stop_memory_compression() -> None:
    """只回收已经启动的任务，关机时不初始化模型或连接。"""
    from mediZJ.memory.short_term import ShortTermMemory

    memory = ShortTermMemory._instance
    if memory is not None:
        await memory.shutdown()


async def stop_evolution_worker():
    """平滑停止自进化评审工作器。"""
    from mediZJ.evolution import EvolutionService

    await EvolutionService().stop()

# 上传目录通过鉴权路由提供，避免患者图片公开暴露
_uploads_path = _PROJECT_ROOT / "mediZJ" / "data" / "uploads"
_uploads_path.mkdir(parents=True, exist_ok=True)


@app.get("/uploads/{filename}")
async def get_uploaded_image(
    filename: str,
    user: dict = Depends(get_current_user),
):
    """读取当前用户上传的图片；旧文件仅管理员可访问。"""

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        metadata = ImageUploadService(upload_dir=_uploads_path).ensure_owned(
            safe_name, user["user_id"], is_admin=user["role"] == "admin"
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return FileResponse(
        _uploads_path / safe_name,
        media_type=metadata["content_type"] if metadata else None,
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/")
async def root():
    return {"message": "MediZJ API"}
