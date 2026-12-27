"""认证接口模型。"""

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from mediZJ.api.passwords import MAX_PASSWORD_LENGTH


class LoginRequest(BaseModel):
    """账号和密码。角色只由服务端分配。"""

    model_config = ConfigDict(extra="forbid")
    username: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    password: SecretStr = Field(min_length=1, max_length=MAX_PASSWORD_LENGTH)


class UserResponse(BaseModel):
    """当前登录用户。"""

    user_id: str
    username: str
    role: str


class LogoutResponse(BaseModel):
    """退出登录结果。"""

    success: bool = True
