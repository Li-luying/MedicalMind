"""登录认证与权限依赖。"""

import hashlib
import hmac
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Request, Response, status

from mediZJ.api.passwords import MAX_PASSWORD_LENGTH, USERNAME, load_accounts, verify_password
from mediZJ.memory.session_db import SessionDB


COOKIE_NAME = "medizj_session"


class AuthConfigurationError(RuntimeError):
    """No usable server-side password configuration."""


class AuthService:
    """仅允许服务端配置的账号登录，SQLite 负责保存用户和会话。"""

    def __init__(self, db: Optional[SessionDB] = None):
        self.db = db or SessionDB()
        raw = os.getenv("MEDIZJ_PASSWORD_HASHES", "")
        self._accounts = load_accounts(raw)
        self._admin = os.getenv("MEDIZJ_ADMIN_USERNAME", "").strip().casefold()
        # 免密时代的令牌，以及账号、密码或管理员配置变更前的令牌一律失效。
        self._session_key = hashlib.sha256(
            f"medizj-password-v1\0{self._admin}\0{raw}".encode()
        ).digest()

    def _hash_token(self, token: str) -> str:
        return hmac.digest(self._session_key, token.encode(), "sha256").hex()

    def _role(self, username: str) -> str:
        return "admin" if username.casefold() == self._admin else "user"

    def login(self, username: str, password: str) -> tuple[Dict[str, Any], str, datetime]:
        """校验成功后才写入用户信息并签发令牌。"""

        username = username.strip()
        if not self._accounts:
            raise AuthConfigurationError("未配置有效的登录账号")
        if not USERNAME.fullmatch(username) or not 1 <= len(password) <= MAX_PASSWORD_LENGTH:
            raise PermissionError("账号或密码错误")

        account = self._accounts.get(username.casefold())
        # 未知账号也完成相同开销的校验，不向客户端区分账号和密码错误。
        verifier = (account or next(iter(self._accounts.values())))[1]
        if not verify_password(password, verifier) or account is None:
            raise PermissionError("账号或密码错误")
        name = account[0]
        user = self.db.get_or_create_user(username=name, role=self._role(name))
        if not user.get("is_active", 1):
            raise PermissionError("账号或密码错误")

        token = secrets.token_urlsafe(32)
        expires_at = datetime.now(timezone.utc) + timedelta(
            days=int(os.getenv("AUTH_SESSION_DAYS", "7"))
        )
        self.db.save_auth_session(
            token_hash=self._hash_token(token),
            user_id=user["user_id"],
            expires_at=expires_at.isoformat(),
        )
        return user, token, expires_at

    def authenticate(self, token: Optional[str]) -> Optional[Dict[str, Any]]:
        """校验 Cookie 令牌，返回当前用户。"""

        if not token or not self._accounts:
            return None
        token_hash = self._hash_token(token)
        auth_session = self.db.get_auth_session(token_hash)
        if auth_session is None:
            return None
        username = auth_session["username"]
        if (
            not auth_session.get("is_active")
            or username.casefold() not in self._accounts
            or auth_session["role"] != self._role(username)
        ):
            self.db.delete_auth_session(token_hash)
            return None
        expires_at = datetime.fromisoformat(auth_session["expires_at"])
        now = (
            datetime.now(timezone.utc)
            if expires_at.tzinfo is not None
            else datetime.now()
        )
        if expires_at <= now:
            self.db.delete_auth_session(token_hash)
            return None
        return {
            "user_id": auth_session["user_id"],
            "username": auth_session["username"],
            "role": auth_session["role"],
        }

    def logout(self, token: Optional[str]) -> None:
        """撤销当前登录令牌。"""

        if token:
            self.db.delete_auth_session(self._hash_token(token))


_auth_service = AuthService()


def get_auth_service() -> AuthService:
    """提供认证服务，便于测试替换。"""

    return _auth_service


def get_current_user(request: Request) -> Dict[str, Any]:
    """从请求状态读取认证中间件解析出的用户。"""

    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="请先登录",
        )
    return user


def require_admin(
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    """仅允许管理员访问。"""

    if user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限",
        )
    return user


def _secure_cookie() -> bool:
    return os.getenv("AUTH_COOKIE_SECURE", "false").lower() in {"1", "true", "yes"}


def set_auth_cookie(
    response: Response,
    token: str,
    expires_at: datetime,
) -> None:
    """设置安全登录 Cookie。"""

    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        expires=expires_at,
        httponly=True,
        secure=_secure_cookie(),
        samesite="strict",
        path="/",
    )


def clear_auth_cookie(response: Response) -> None:
    """删除登录 Cookie。"""

    response.delete_cookie(
        key=COOKIE_NAME, path="/", secure=_secure_cookie(), httponly=True, samesite="strict"
    )
