"""登录、退出和当前用户接口。"""

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from mediZJ.api.auth import (
    COOKIE_NAME,
    AuthConfigurationError,
    AuthService,
    clear_auth_cookie,
    get_auth_service,
    get_current_user,
    require_admin,
    set_auth_cookie,
)
from mediZJ.api.models.auth import LoginRequest, LogoutResponse, UserResponse


router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=UserResponse)
def login(
    body: LoginRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
):
    """密码校验在线程池执行，避免阻塞流式对话。"""

    try:
        user, token, expires_at = service.login(body.username, body.password.get_secret_value())
    except AuthConfigurationError as exc:
        raise HTTPException(status_code=503, detail="登录服务暂不可用") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail="账号或密码错误") from exc

    service.logout(request.cookies.get(COOKIE_NAME))
    set_auth_cookie(response, token, expires_at)
    return UserResponse(
        user_id=user["user_id"],
        username=user["username"],
        role=user["role"],
    )


@router.post("/logout", response_model=LogoutResponse)
async def logout(
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
):
    """退出并撤销当前会话。"""

    service.logout(request.cookies.get(COOKIE_NAME))
    clear_auth_cookie(response)
    return LogoutResponse()


@router.get("/me", response_model=UserResponse)
async def me(
    user: Dict[str, Any] = Depends(get_current_user),
):
    """返回当前登录用户。"""

    return UserResponse(**user)


@router.get("/admin-check", status_code=204, include_in_schema=False)
async def admin_asset_check(_user: dict = Depends(require_admin)) -> Response:
    """供反向代理验证管理端模块下载权限，接口本身仍各自验证角色。"""
    return Response(status_code=204)
