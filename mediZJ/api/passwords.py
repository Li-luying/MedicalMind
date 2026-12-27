"""Password verifiers for the server-managed account list.

Run `python -m mediZJ.api.passwords <username> ...` to prepare a .env entry.
"""

import hashlib
import json
import re
import secrets
from getpass import getpass

USERNAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
MAX_PASSWORD_LENGTH = 256
_ITERATIONS = 600_000
_PREFIX = f"pbkdf2_sha256:{_ITERATIONS}:"
_FORMAT = re.compile(re.escape(_PREFIX) + r"[a-f0-9]{32}:[a-f0-9]{64}")


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)


def hash_password(password: str) -> str:
    """Create a verifier with an independent, randomly generated salt."""
    if not 1 <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError("密码长度无效")
    salt = secrets.token_bytes(16)
    return f"{_PREFIX}{salt.hex()}:{_derive(password, salt).hex()}"


def verify_password(password: str, verifier: str) -> bool:
    """Compare against a verifier already validated by load_accounts."""
    _, _, salt, expected = verifier.split(":")
    return secrets.compare_digest(
        _derive(password, bytes.fromhex(salt)), bytes.fromhex(expected)
    )


def load_accounts(raw: str) -> dict[str, tuple[str, str]]:
    """Reject the entire configuration on a malformed record or ambiguous name."""

    def parse_pairs(pairs: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
        accounts: dict[str, tuple[str, str]] = {}
        for username, verifier in pairs:
            key = username.casefold()
            if (
                not USERNAME.fullmatch(username)
                or key in accounts
                or not isinstance(verifier, str)
                or not _FORMAT.fullmatch(verifier)
            ):
                raise ValueError("Invalid account configuration")
            accounts[key] = (username, verifier)
        return accounts

    try:
        parsed = json.loads(raw, object_pairs_hook=parse_pairs)
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="生成登录配置，密码通过隐藏输入读取。")
    parser.add_argument("users", nargs="+")
    args = parser.parse_args()
    hashes: dict[str, str] = {}
    for user in args.users:
        if not USERNAME.fullmatch(user) or user.casefold() in {
            u.casefold() for u in hashes
        }:
            parser.error("用户名无效或重复")
        value = getpass(f"{user} 的密码 ")
        if not 1 <= len(value) <= MAX_PASSWORD_LENGTH or value != getpass(
            "再次输入密码 "
        ):
            parser.error("密码长度无效或两次输入不一致")
        hashes[user] = hash_password(value)
    print(f"MEDIZJ_PASSWORD_HASHES='{json.dumps(hashes, separators=(',', ':'))}'")
