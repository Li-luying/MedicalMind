"""会话管理路由"""
import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query

from mediZJ.api.models.session import SessionListItem, SessionListResponse, SessionDetail
from mediZJ.api.services.session_service import list_sessions, count_sessions, get_session_detail, delete_session
from mediZJ.api.services.chat_service import _get_session_lock
from mediZJ.api.services.chat_progress import public_replay
from mediZJ.api.auth import get_current_user

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("", response_model=SessionListResponse, response_model_exclude_unset=True)
async def get_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: dict = Depends(get_current_user),
):
    """获取会话列表（SQLite 同步驱动，下线程执行）"""
    sessions, total = await asyncio.gather(
        asyncio.to_thread(list_sessions, limit, offset, user["user_id"]),
        asyncio.to_thread(count_sessions, user["user_id"]),
    )
    if user["role"] != "admin":
        visible = {"session_id", "first_question", "created_at", "message_count"}
        sessions = [SessionListItem(**item.model_dump(include=visible)) for item in sessions]
    return SessionListResponse(sessions=sessions, total=total)


@router.get("/{session_id}", response_model=SessionDetail, response_model_exclude_unset=True)
async def get_session(
    session_id: str,
    user: dict = Depends(get_current_user),
):
    """获取会话详情"""
    detail = await asyncio.to_thread(
        get_session_detail,
        session_id,
        user["user_id"],
    )
    if not detail:
        raise HTTPException(status_code=404, detail="Session not found")
    if user["role"] != "admin":
        # 显式选择公开字段，避免以后新增的诊断指标自动进入旧会话回放。
        detail = SessionDetail(**detail.model_dump(include={
            "session_id", "question", "answer", "total_time", "time_to_first_token",
            "created_at", "suggestions", "turns", "agent_events",
        }))
        detail.agent_events = public_replay(detail.agent_events)
        visible = {
            "assistant_message_id", "role", "content", "timestamp", "citations", "suggestions",
            "total_time", "time_to_first_token", "agent_events",
        }
        for turn in detail.turns:
            msg = {key: value for key, value in turn.assistant_message.items() if key in visible}
            if msg.get("agent_events"):
                msg["agent_events"] = public_replay(msg["agent_events"])
            turn.assistant_message = msg
    return detail


@router.delete("/{session_id}")
async def remove_session(
    session_id: str,
    user: dict = Depends(get_current_user),
):
    """删除会话"""
    lock = _get_session_lock(session_id)
    if lock.locked():
        raise HTTPException(status_code=409, detail="会话正在处理，请稍后再删除")
    async with lock:
        success = await asyncio.to_thread(delete_session, session_id, user["user_id"])
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "deleted", "session_id": session_id}
