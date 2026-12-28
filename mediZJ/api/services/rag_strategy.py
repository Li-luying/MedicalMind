"""本机各 Worker 共享的知识库检索策略。每次读取磁盘，缺省使用经典检索。"""

import os
import stat
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

Strategy = Literal["classic", "adaptive"]
_DIRECTORY = Path(__file__).resolve().parents[2] / "memory/data/rag"


class StrategySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    strategy: Strategy


class StrategyUnavailableError(RuntimeError):
    """策略配置损坏或存储不可用。"""


def _settings_path() -> Path:
    directory = _DIRECTORY.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_mode & 0o077:
        raise PermissionError("配置目录权限异常")
    path = _DIRECTORY / "strategy.json"
    if path.is_symlink():
        raise PermissionError("配置文件不能是符号链接")
    return path


def get_strategy() -> Strategy:
    """只有从未配置时使用默认值，不能把配置损坏显示成已启用经典检索。"""
    try:
        path = _settings_path()
        if not stat.S_ISREG(path.stat().st_mode):
            raise OSError("配置文件类型错误")
        with path.open("rb") as stream:
            raw = stream.read(1025)
        if len(raw) > 1024:
            raise OSError("配置过大")
        return StrategySettings.model_validate_json(raw).strategy
    except FileNotFoundError:
        return "classic"
    except (OSError, ValidationError):
        raise StrategyUnavailableError("无法读取检索策略") from None


def set_strategy(strategy: Strategy) -> Strategy:
    """同目录独立临时文件 + 原子替换。并发保存时以最后一次成功替换为准。"""
    settings = StrategySettings(strategy=strategy)
    try:
        _DIRECTORY.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = _settings_path()
        fd, name = tempfile.mkstemp(dir=_DIRECTORY)
        try:
            with os.fdopen(fd, "wb") as temp:
                temp.write(settings.model_dump_json().encode("utf-8"))
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(name, path)
        except OSError:
            Path(name).unlink(missing_ok=True)
            raise
    except OSError:
        raise StrategyUnavailableError("无法保存检索策略") from None
    return settings.strategy
