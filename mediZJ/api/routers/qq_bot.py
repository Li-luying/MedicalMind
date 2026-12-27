"""管理员单群配置与 QQ 官方回调入口。"""

from __future__ import annotations

import asyncio
import sqlite3
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from nacl.exceptions import CryptoError

from mediZJ.api.auth import require_admin
from mediZJ.api.services.qq_bot_service import QQBotService, verify_callback
from mediZJ.api.services.qq_bot_store import (
    BIND_SECONDS,
    InvalidSettings,
    QQBotStore,
    QQSettingsUpdate,
    SettingsConflict,
)

router = APIRouter(prefix="/api/qq-bot", tags=["QQ 机器人"])
bot = QQBotService(QQBotStore())
_MAX_BODY = 64 * 1024
_STORAGE_ERRORS = (OSError, sqlite3.Error, CryptoError, ValueError)


async def _admin(request: Request, response: Response, _user: dict = Depends(require_admin)) -> None:
    response.headers["Cache-Control"] = "no-store"
    if request.method == "GET":
        return
    origin = request.headers.get("origin")
    site = request.headers.get("sec-fetch-site")
    if (
        request.headers.get("x-medicalmind-action") != "qq-bot"
        or site not in (None, "same-origin")
        or (origin and not site and urlsplit(origin).netloc != request.headers.get("host"))
    ):
        raise HTTPException(403, "请在当前站点的管理页面操作")


async def _storage(action, *args):
    try:
        return await asyncio.to_thread(action, *args)
    except SettingsConflict:
        raise HTTPException(409, "配置已更新，请刷新页面后重试") from None
    except InvalidSettings as exc:
        raise HTTPException(422, str(exc)) from None
    except _STORAGE_ERRORS:
        raise HTTPException(503, "机器人配置暂不可用") from None


@router.get("/config", dependencies=[Depends(_admin)])
async def get_config() -> dict:
    return await _storage(bot.store.status)


@router.put("/config", dependencies=[Depends(_admin)])
async def save_config(update: QQSettingsUpdate) -> dict:
    await _storage(bot.store.save, update.revision, update)
    await bot.stop()
    return await get_config()


@router.delete("/config", dependencies=[Depends(_admin)])
async def clear_config(revision: int = Query(ge=0)) -> dict:
    await _storage(bot.store.save, revision, None)
    await bot.stop()
    return await get_config()


@router.post("/binding", dependencies=[Depends(_admin)])
async def create_binding(revision: int = Query(ge=0)) -> dict:
    code = await _storage(bot.store.start_binding, revision)
    return {"command": f"/绑定 {code}", "expires_in": BIND_SECONDS}


@router.post("/webhook", include_in_schema=False)
async def webhook(request: Request) -> dict:
    cfg = await _storage(bot.store.read)
    if not cfg.app_secret:
        raise HTTPException(404, "未启用回调")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_BODY:
            raise HTTPException(413, "事件过大")
        body.extend(chunk)
    try:
        event = verify_callback(cfg, request.headers, bytes(body))
    except PermissionError:
        raise HTTPException(401, "验签失败") from None
    except (ValueError, RecursionError):
        raise HTTPException(400, "事件格式无效") from None
    try:
        return await bot.receive(cfg, event)
    except _STORAGE_ERRORS:
        raise HTTPException(503, "机器人暂不可用") from None
