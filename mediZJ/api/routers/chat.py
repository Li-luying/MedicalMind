"""问答路由"""
import asyncio
from fastapi import APIRouter, Depends, Request, UploadFile, File, HTTPException
from starlette.responses import StreamingResponse

from mediZJ.api.models.chat import ChatRequest, ChatResponse, MessageHistory, MessageItem, AnswerRequest, AnswerResponse
from mediZJ.api.services.chat_service import (
    chat_non_stream,
    chat_stream,
    check_session_owner,
    resolve_pending_answer,
    session_owner,
)
from mediZJ.api.auth import get_current_user
from mediZJ.api.services.image_upload_service import (
    ImageUploadError,
    ImageUploadService,
)

router = APIRouter(prefix="/api/chat", tags=["chat"])

def _validate_owned_images(images: list[str] | None, user: dict) -> None:
    """确保聊天引用的每张图片都属于当前用户。"""

    if not images:
        return
    service = ImageUploadService()
    for image_url in images:
        try:
            service.ensure_owned(
                image_url,
                user["user_id"],
                is_admin=user["role"] == "admin",
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Image not found")


def _owned_request(body: ChatRequest, user: dict) -> ChatRequest:
    """只接受页面实际传递的任务引用。用户身份、病历内容和运行参数由服务端决定。"""
    supplied = body.context or {}
    context: dict = {}
    for key in ("triage_task_id", "knowledge_search_id"):
        if key in supplied:
            value = supplied[key]
            if not isinstance(value, str) or not 1 <= len(value) <= 128:
                raise HTTPException(422, "关联记录无效")
            context[key] = value
    if "knowledge_search_id" in context:
        items = supplied.get("citations")
        if not isinstance(items, list) or not 1 <= len(items) <= 5:
            raise HTTPException(422, "请选择有效来源")
        context["citations"] = []
        for item in items:
            doc_id = item.get("doc_id") if isinstance(item, dict) else None
            if not isinstance(doc_id, str) or not 1 <= len(doc_id) <= 512:
                raise HTTPException(422, "请选择有效来源")
            context["citations"].append({"doc_id": doc_id})
    if "triage_task_id" in context and "knowledge_search_id" in context:
        raise HTTPException(422, "只能关联一项任务")
    _validate_owned_images(body.images, user)
    if body.session_id:
        try:
            check_session_owner(body.session_id, user["user_id"])
        except PermissionError as exc:
            raise HTTPException(status_code=404, detail="Session not found") from exc
    return body.model_copy(update={"user_id": user["user_id"], "context": context or None})


@router.post("", response_model=ChatResponse, response_model_exclude_unset=True)
async def chat(
    request: ChatRequest,
    user: dict = Depends(get_current_user),
):
    """非流式问答"""
    authenticated_request = _owned_request(request, user)
    result = await chat_non_stream(authenticated_request)
    if user["role"] == "admin":
        return result
    return ChatResponse(
        answer=result.answer, suggestions=result.suggestions, session_id=result.session_id,
        assistant_message_id=result.assistant_message_id, total_time=result.total_time,
        timeout_occurred=result.timeout_occurred, citations=result.citations,
    )


@router.post("/stream")
async def chat_stream_endpoint(
    chat_req: ChatRequest,
    http_request: Request,
    user: dict = Depends(get_current_user),
):
    """流式问答（换行分隔 JSON）"""
    authenticated_request = _owned_request(chat_req, user)
    return StreamingResponse(
        chat_stream(
            authenticated_request,
            http_request,
            include_internal=user["role"] == "admin",
        ),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
    )


@router.post("/answer", response_model=AnswerResponse)
async def submit_answer(
    request: AnswerRequest,
    user: dict = Depends(get_current_user),
):
    """提交问卷答案（用于交互式问诊）

    答案经会话级信号队列传递给正在 interrupt 挂起的 SSE 流，
    由 SSE 内部用 Command(resume=...) 恢复图执行。
    同时保留 QuestionnaireManager.resolve 用于幂等校验（未命中时降级）。
    """
    if session_owner(request.session_id) != user["user_id"]:
        raise HTTPException(status_code=404, detail="Session not found")

    from mediZJ.api.services.session_runtime import put_answer

    if put_answer(request.session_id, request.answers, request.questionnaire_id):
        return AnswerResponse(success=True, message="答案已提交")

    # 无活动信号队列（非流式/已清理）：回退到 QuestionnaireManager 兼容逻辑
    resolved = resolve_pending_answer(request.session_id, request.questionnaire_id, request.answers)
    if resolved:
        return AnswerResponse(success=True, message="答案已提交")
    else:
        return AnswerResponse(success=False, message="未找到对应问卷或问卷已完成")


@router.get("/history/{session_id}", response_model=MessageHistory)
async def get_chat_history(
    session_id: str,
    user: dict = Depends(get_current_user),
):
    """获取会话历史"""
    from mediZJ.memory.session_db import SessionDB

    db = SessionDB()
    session_data = await asyncio.to_thread(
        db.get_session,
        session_id,
        user["user_id"],
    )
    if session_data is None:
        raise HTTPException(status_code=404, detail="Session not found")

    # 压缩后的短期上下文只给模型使用。界面始终读取持久化的原始消息和附件。
    raw_messages = [
        message for message in session_data.get("messages", [])
        if message.get("role") in ("user", "assistant")
    ][-50:]

    messages = [
        MessageItem(
            role=msg.get("role", "unknown"),
            content=msg.get("content", ""),
            images=(
                msg["images"]
                if isinstance(msg.get("images"), list)
                else None
            ),
            timestamp=msg.get("timestamp")
        )
        for msg in raw_messages
    ]

    return MessageHistory(session_id=session_id, messages=messages)


@router.post("/upload-image")
async def upload_image(
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
):
    """上传聊天图片（用于多模态分析）"""
    try:
        saved = await ImageUploadService().save(file, user["user_id"])
    except ImageUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "url": saved.url,
        "filename": saved.original_name,
        "size": saved.size,
        "content_type": saved.content_type,
    }
