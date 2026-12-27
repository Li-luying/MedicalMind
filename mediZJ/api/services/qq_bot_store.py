"""QQ 机器人私有配置、单群绑定和消息去重。不会保存群聊文本或成员资料。"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

from nacl.secret import SecretBox
from pydantic import BaseModel, ConfigDict, Field, SecretStr

OPENID_PATTERN = r"^[A-Za-z0-9_-]{8,128}$"
BIND_SECONDS = 600
ReplyMode = Literal["mention", "natural", "lively"]


class InvalidSettings(ValueError):
    """仅允许固定配置提示返回给管理员。"""


class SettingsConflict(ValueError):
    """配置已变化，拒绝通过过期页面覆盖或开启回复。"""


class QQSettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    revision: int = Field(ge=0)
    app_id: str = Field(pattern=r"^[0-9]{5,24}$")
    app_secret: SecretStr | None = Field(default=None, min_length=8, max_length=128)
    group_openid: str = Field(default="", pattern=r"^(?:[A-Za-z0-9_-]{8,128})?$")
    enabled: bool
    reply_mode: ReplyMode = "mention"


@dataclass(frozen=True)
class QQSettings:
    revision: int = 0
    app_id: str = ""
    app_secret: str = field(default="", repr=False)
    group_openid: str = ""
    enabled: bool = False
    # 兼容已保存的配置，升级时不能把旧的仅 @ 权限自动扩大。
    reply_mode: ReplyMode = "mention"

    def allows(self, group: str) -> bool:
        return bool(
            self.enabled
            and self.app_id
            and self.app_secret
            and group
            and group == self.group_openid
        )


class QQBotStore:
    """同一台服务器的 worker 共享事务。首次保存前不创建目录或密钥。"""

    def __init__(self, directory: Path | None = None):
        self.directory = (
            directory or Path(__file__).resolve().parents[2] / "memory/data/qq-bot"
        )
        self.db = self.directory / "bot.sqlite3"
        self.key = self.directory / "settings.key"

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        if write:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.directory.is_symlink() or self.directory.stat().st_mode & 0o077:
                raise PermissionError("QQ 配置目录权限异常")
            self.db.touch(exist_ok=True, mode=0o600)
        with closing(sqlite3.connect(self.db, timeout=2)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, revision INTEGER, payload BLOB)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS binding (code TEXT, expires INTEGER, candidate TEXT)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS seen (digest TEXT PRIMARY KEY, expires INTEGER)"
                )
            yield conn

    def _box(self, *, create: bool = False) -> SecretBox:
        if create and not self.key.exists():
            with os.fdopen(
                os.open(self.key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
            ) as f:
                f.write(secrets.token_bytes(SecretBox.KEY_SIZE))
                f.flush()
                os.fsync(f.fileno())
        if self.key.is_symlink() or self.key.stat().st_mode & 0o077:
            raise PermissionError("QQ 密钥文件权限异常")
        return SecretBox(self.key.read_bytes())

    def _read(self, conn: sqlite3.Connection) -> QQSettings:
        row = conn.execute("SELECT revision, payload FROM config WHERE id=1").fetchone()
        if row is None:
            return QQSettings()
        payload = json.loads(self._box().decrypt(row[1])) if row[1] else {}
        return QQSettings(revision=row[0], **payload)

    def _initialized(self) -> bool:
        return self.db.exists() and self.db.stat().st_size > 0

    def read(self) -> QQSettings:
        if not self._initialized():
            return QQSettings()
        with self._transaction() as conn:
            return self._read(conn)

    def status(self) -> dict:
        config = QQSettings()
        pending = None
        if self._initialized():
            with self._transaction() as conn:
                config = self._read(conn)
                pending = conn.execute(
                    "SELECT candidate FROM binding WHERE expires > ?", (time.time(),)
                ).fetchone()
        return {
            "revision": config.revision,
            "app_id": config.app_id,
            "has_secret": bool(config.app_secret),
            "group_openid": config.group_openid,
            "enabled": config.enabled,
            "reply_mode": config.reply_mode,
            "candidate": pending[0] if pending else "",
        }

    def save(self, revision: int, update: QQSettingsUpdate | None) -> None:
        with self._transaction(write=True) as conn:
            current = self._read(conn)
            if current.revision != revision:
                raise SettingsConflict
            payload = None
            if update:
                secret = (
                    update.app_secret.get_secret_value() if update.app_secret else ""
                )
                if not secret and update.app_id == current.app_id:
                    secret = current.app_secret
                if (
                    not secret
                    or not secret.isascii()
                    or not secret.isprintable()
                    or " " in secret
                ):
                    raise InvalidSettings("请为当前 AppID 填写有效的 AppSecret")
                if update.enabled and not update.group_openid:
                    raise InvalidSettings("请先指定一个测试群")
                if update.group_openid.isdigit() and len(update.group_openid) <= 12:
                    raise InvalidSettings("请填写群 OpenID，不能使用普通 QQ 群号")
                if current.app_id != update.app_id and (
                    update.enabled or update.group_openid
                ):
                    raise InvalidSettings("更换机器人后请先保存凭据，再绑定测试群")
                raw = json.dumps(
                    {
                        "app_id": update.app_id,
                        "app_secret": secret,
                        "group_openid": update.group_openid,
                        "enabled": update.enabled,
                        "reply_mode": update.reply_mode,
                    }
                ).encode()
                payload = bytes(self._box(create=True).encrypt(raw))
            conn.execute(
                "INSERT OR REPLACE INTO config VALUES (1, ?, ?)",
                (revision + 1, payload),
            )
            conn.execute("DELETE FROM binding")

    def start_binding(self, revision: int) -> str:
        with self._transaction(write=True) as conn:
            cfg = self._read(conn)
            if cfg.revision != revision:
                raise SettingsConflict
            if cfg.enabled or not cfg.app_secret:
                raise InvalidSettings("请先保存凭据并暂停群回复")
            code = secrets.token_hex(6)
            conn.execute("DELETE FROM binding")
            conn.execute(
                "INSERT INTO binding VALUES (?, ?, '')",
                (
                    hashlib.sha256(code.encode()).hexdigest(),
                    int(time.time()) + BIND_SECONDS,
                ),
            )
            return code

    def accept_binding(self, revision: int, group: str, code: str) -> None:
        with self._transaction(write=True) as conn:
            cfg = self._read(conn)
            if cfg.revision != revision or cfg.enabled or not cfg.app_secret:
                return
            row = conn.execute(
                "SELECT code FROM binding WHERE expires > ? AND candidate=''",
                (time.time(),),
            ).fetchone()
            if row and hmac.compare_digest(
                row[0], hashlib.sha256(code.encode()).hexdigest()
            ):
                conn.execute("UPDATE binding SET candidate=?, code=''", (group,))

    def claim(
        self,
        cfg: QQSettings,
        message_id: str,
        cooldown: tuple[str, int] | None = None,
    ) -> bool:
        """同一事务认领消息和发言时段，只保留 ID 摘要和到期时间。

        即使普通消息落在冷却期，也要认领 ID，避免 QQ 重试时补发迟到的回复。
        独立发言时段让健康话题不受闲聊影响，明确提问不参与自动接话限频。
        """
        digest = hashlib.sha256(f"{cfg.app_id}\0{message_id}".encode()).hexdigest()
        with self._transaction(write=True) as conn:
            if self._read(conn).revision != cfg.revision:
                return False
            now = int(time.time())
            conn.execute("DELETE FROM seen WHERE expires <= ?", (now,))
            result = conn.execute(
                "INSERT OR IGNORE INTO seen VALUES (?, ?)", (digest, now + 900)
            )
            if result.rowcount != 1:
                return False
            if cooldown is None:
                return True
            lane, seconds = cooldown
            key = f"auto:{cfg.revision}:{lane}"
            slot = conn.execute(
                "INSERT OR IGNORE INTO seen VALUES (?, ?)", (key, now + seconds)
            )
            return slot.rowcount == 1
