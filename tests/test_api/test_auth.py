"""账号密码登录与用户数据隔离测试。"""

import hashlib
from contextlib import closing
from datetime import datetime, timedelta

import pytest

from mediZJ.api.auth import AuthService
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import TEST_PASSWORD, login_payload


@pytest.fixture
def db(tmp_path):
    """每个用例使用独立数据库。"""

    SessionDB.reset()
    instance = SessionDB(str(tmp_path / "auth.db"))
    yield instance
    SessionDB.reset()


def test_login_auto_creates_and_reuses_user(db):
    """同一用户名忽略大小写并复用用户。"""

    service = AuthService(db)
    first, token, _ = service.login("Alice", TEST_PASSWORD)
    second, _, _ = service.login("alice", TEST_PASSWORD)

    assert first["user_id"] == second["user_id"]
    assert service.authenticate(token)["username"] == "Alice"


def test_admin_username_comes_from_environment(db, monkeypatch):
    """配置的管理员用户名获得管理员角色。"""

    monkeypatch.setenv("MEDIZJ_ADMIN_USERNAME", "root_user")
    user, _, _ = AuthService(db).login("ROOT_USER", TEST_PASSWORD)

    assert user["role"] == "admin"


def test_legacy_profile_is_attached_to_new_account(db):
    """旧版以用户名为键的画像迁移到新用户 UUID。"""

    db.upsert_profile("legacy_user", content="旧画像")
    user, _, _ = AuthService(db).login("legacy_user", TEST_PASSWORD)

    assert db.get_profile(user["user_id"])["content"] == "旧画像"
    assert db.get_profile("legacy_user") is None


def test_logout_and_expired_session_are_rejected(db):
    """退出及过期令牌不能继续认证。"""

    service = AuthService(db)
    user, token, _ = service.login("bob", TEST_PASSWORD)
    service.logout(token)
    assert service.authenticate(token) is None

    expired_token = "expired-token"
    db.save_auth_session(
        service._hash_token(expired_token),
        user["user_id"],
        (datetime.now() - timedelta(seconds=1)).isoformat(),
    )
    assert service.authenticate(expired_token) is None


def test_session_rows_are_isolated_by_user(db):
    """会话列表、详情和删除均按 user_id 隔离。"""

    alice = db.get_or_create_user("alice")
    bob = db.get_or_create_user("bob")
    db.save_turn(
        session_id="session-a",
        turn_index=0,
        user_msg={"content": "问题", "timestamp": datetime.now().isoformat()},
        assistant_msg={"content": "回答", "timestamp": datetime.now().isoformat()},
        user_id=alice["user_id"],
    )

    assert db.get_session("session-a", alice["user_id"]) is not None
    assert db.get_session("session-a", bob["user_id"]) is None
    assert db.count_sessions(alice["user_id"]) == 1
    assert db.count_sessions(bob["user_id"]) == 0
    assert db.delete_session("session-a", bob["user_id"]) is False
    assert db.delete_session("session-a", alice["user_id"]) is True


def test_cannot_append_to_another_users_session(db):
    """伪造相同 session_id 不能追加消息。"""

    alice = db.get_or_create_user("alice")
    bob = db.get_or_create_user("bob")
    message = {"content": "内容", "timestamp": datetime.now().isoformat()}
    db.save_turn("shared", 0, message, message, user_id=alice["user_id"])

    with pytest.raises(PermissionError):
        db.save_turn("shared", 1, message, message, user_id=bob["user_id"])


def test_api_requires_login_and_sets_cookie(db, monkeypatch):
    """业务 API 需要登录，登录后可恢复当前用户。"""

    from fastapi.testclient import TestClient

    import mediZJ.api.auth as auth_module
    from mediZJ.api.main import app

    monkeypatch.setattr(auth_module, "_auth_service", AuthService(db))
    with TestClient(app) as client:
        assert client.get("/api/sessions").status_code == 401

        login_response = client.post(
            "/api/auth/login",
            json=login_payload("api_user"),
        )
        assert login_response.status_code == 200
        assert "medizj_session" in login_response.cookies

        me_response = client.get("/api/auth/me")
        assert me_response.status_code == 200
        assert me_response.json()["username"] == "api_user"
        assert client.get("/api/sessions").status_code == 200


def test_regular_user_cannot_mutate_knowledge(db, monkeypatch):
    """普通用户无法执行知识库写操作。"""

    from fastapi.testclient import TestClient

    import mediZJ.api.auth as auth_module
    from mediZJ.api.main import app

    monkeypatch.setattr(auth_module, "_auth_service", AuthService(db))
    with TestClient(app) as client:
        client.post("/api/auth/login", json=login_payload("normal_user"))
        response = client.delete("/api/knowledge/documents/not-found")
        assert response.status_code == 403


def test_evolution_operations_require_admin(db, monkeypatch):
    """自进化观测和治理接口仅管理员可访问。"""

    from fastapi.testclient import TestClient

    import mediZJ.api.auth as auth_module
    from mediZJ.api.main import app
    from mediZJ.evolution.service import EvolutionService
    from mediZJ.evolution.storage import EvolutionStorage

    EvolutionStorage.reset()
    EvolutionService.reset()
    storage = EvolutionStorage(db.db_path)
    EvolutionService(storage=storage)
    monkeypatch.setattr(auth_module, "_auth_service", AuthService(db))

    with TestClient(app) as client:
        client.post("/api/auth/login", json=login_payload("normal_user"))
        assert client.get("/api/evolution/overview").status_code == 403
        assert client.get("/api/evolution/jobs").status_code == 403

        client.post("/api/auth/logout")
        client.post("/api/auth/login", json=login_payload("admin"))
        assert client.get("/api/evolution/overview").status_code == 200
        assert client.get("/api/evolution/jobs").status_code == 200

    EvolutionService.reset()
    EvolutionStorage.reset()


def test_unlisted_or_wrong_password_never_creates_users(db):
    import sqlite3

    service = AuthService(db)
    for name, password in [
        ("guest", TEST_PASSWORD),
        ("Alice", "wrong"),
        ("bob", ""),
        ("admin", "x" * 257),
        ("invalid name", TEST_PASSWORD),
    ]:
        with pytest.raises(PermissionError, match="账号或密码错误"):
            service.login(name, password)

    with closing(sqlite3.connect(db.db_path)) as conn, conn:
        assert conn.execute("SELECT username FROM users").fetchall() == [("default",)]
        assert conn.execute("SELECT COUNT(*) FROM auth_sessions").fetchone()[0] == 0


def test_invalid_configuration_denies_login_and_old_cookies(
    db, monkeypatch, account_verifier
):
    import json

    from mediZJ.api.auth import AuthConfigurationError

    _, token, _ = AuthService(db).login("bob", TEST_PASSWORD)
    for raw in (
        "",
        "{}",
        "null",
        "[]",
        "{broken",
        '{"bob": "plaintext"}',
        json.dumps({"bob": account_verifier, "Bob": account_verifier}),
        json.dumps({"bob": account_verifier, "bad name": account_verifier}),
        json.dumps({"bob": account_verifier, "nested": {"guest": account_verifier}}),
        f'{{"bob":"{account_verifier}","bob":"{account_verifier}"}}',
    ):
        monkeypatch.setenv("MEDIZJ_PASSWORD_HASHES", raw)
        service = AuthService(db)
        assert service.authenticate(token) is None
        with pytest.raises(AuthConfigurationError):
            service.login("bob", TEST_PASSWORD)


def test_password_hashes_use_distinct_salts_and_preserve_spaces():
    from mediZJ.api.passwords import hash_password, verify_password

    password = " 口令 " + "x" * 252
    first, second = hash_password(password), hash_password(password)
    assert first != second
    assert password not in first
    assert verify_password(password, first)
    assert not verify_password(password.strip(), second)
    for invalid in ("", "x" * 257):
        with pytest.raises(ValueError):
            hash_password(invalid)


def test_password_change_invalidates_legacy_and_current_sessions(db, monkeypatch):
    import json

    from mediZJ.api.passwords import hash_password

    service = AuthService(db)
    user, token, expiry = service.login("bob", TEST_PASSWORD)
    db.save_auth_session(
        hashlib.sha256(b"legacy").hexdigest(), user["user_id"], expiry.isoformat()
    )
    assert service.authenticate("legacy") is None
    assert AuthService(db).authenticate(token) is not None

    new_password = "new-test-password"
    monkeypatch.setenv(
        "MEDIZJ_PASSWORD_HASHES", json.dumps({"bob": hash_password(new_password)})
    )
    updated = AuthService(db)
    assert updated.authenticate(token) is None
    with pytest.raises(PermissionError):
        updated.login("bob", TEST_PASSWORD)
    assert updated.login("bob", new_password)[0]["user_id"] == user["user_id"]


def test_role_change_revokes_admin_and_disabled_users_cannot_log_in(db, monkeypatch):
    import sqlite3

    old, token, _ = AuthService(db).login("admin", TEST_PASSWORD)
    assert old["role"] == "admin"
    monkeypatch.setenv("MEDIZJ_ADMIN_USERNAME", "root_user")
    service = AuthService(db)
    assert service.authenticate(token) is None
    regular, token, _ = service.login("admin", TEST_PASSWORD)
    assert regular["user_id"] == old["user_id"]
    assert regular["role"] == "user"

    with closing(sqlite3.connect(db.db_path)) as conn, conn:
        conn.execute(
            "UPDATE users SET is_active = 0 WHERE user_id = ?", (old["user_id"],)
        )
    assert service.authenticate(token) is None
    with pytest.raises(PermissionError):
        service.login("admin", TEST_PASSWORD)


def test_bad_request_never_echoes_password_or_sets_cookie(db, monkeypatch):
    from fastapi.testclient import TestClient

    import mediZJ.api.auth as auth_module
    from mediZJ.api.main import app

    monkeypatch.setattr(auth_module, "_auth_service", AuthService(db))
    client = TestClient(app)
    for payload in [
        {"username": "bob"},
        {"username": "bob", "password": ""},
        {"username": "bob", "password": "x" * 257},
        {"username": "bob", "password": 123},
        {"username": "bob", "password": TEST_PASSWORD, "role": "admin"},
        {"username": "invalid name", "password": TEST_PASSWORD},
    ]:
        res = client.post("/api/auth/login", json=payload)
        assert res.status_code == 422
        assert res.json() == {"detail": "请填写有效的账号和密码"}
        assert not res.cookies

    for payload in [login_payload("unknown"), {"username": "bob", "password": "wrong"}]:
        res = client.post("/api/auth/login", json=payload)
        assert res.status_code == 401
        assert res.json() == {"detail": "账号或密码错误"}
        assert not res.cookies
        assert "www-authenticate" not in res.headers

    monkeypatch.delenv("MEDIZJ_PASSWORD_HASHES")
    monkeypatch.setattr(auth_module, "_auth_service", AuthService(db))
    assert client.post("/api/auth/login", json=login_payload("bob")).status_code == 503


def test_cookie_rotation_and_role_boundaries(db, monkeypatch):
    from fastapi.testclient import TestClient

    import mediZJ.api.auth as auth_module
    import mediZJ.api.routers.dashboard as dashboard
    from mediZJ.api.main import app

    service = AuthService(db)
    monkeypatch.setattr(auth_module, "_auth_service", service)
    monkeypatch.setattr(dashboard, "get_dashboard_stats", lambda: {})
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
    client = TestClient(app, base_url="https://testserver")
    admin_paths = ("/api/dashboard/stats", "/api/health", "/api/knowledge/documents")
    for path in (*admin_paths, "/uploads/file.jpg", "/api/auth/me", "/api/sessions"):
        assert client.get(path).status_code == 401

    res = client.post("/api/auth/login", json=login_payload("alice"))
    assert res.json()["role"] == "user"
    assert TEST_PASSWORD not in res.text
    first = res.cookies[auth_module.COOKIE_NAME]
    for flag in ("httponly", "secure", "samesite=strict", "path=/"):
        assert flag in res.headers["set-cookie"].lower()
    for path in admin_paths:
        assert client.get(path).status_code == 403

    res = client.post("/api/auth/login", json=login_payload("admin"))
    second = res.cookies[auth_module.COOKIE_NAME]
    assert first != second
    assert service.authenticate(first) is None
    assert client.get("/api/auth/me").json()["role"] == "admin"
    assert client.get("/api/dashboard/stats").status_code == 200
    assert client.post("/api/auth/logout").status_code == 200
    assert service.authenticate(second) is None
    assert client.get("/api/auth/me").status_code == 401


def test_concurrent_logins_use_one_identity_and_independent_sessions(db):
    from concurrent.futures import ThreadPoolExecutor

    service = AuthService(db)
    with ThreadPoolExecutor(max_workers=3) as pool:
        logins = list(
            pool.map(
                lambda name: service.login(name, TEST_PASSWORD),
                ["Alice", "ALICE", "alice"],
            )
        )
    assert len({user["user_id"] for user, _, _ in logins}) == 1
    assert len({token for _, token, _ in logins}) == 3
    service.logout(logins[0][1])
    assert service.authenticate(logins[0][1]) is None
    assert all(service.authenticate(token) for _, token, _ in logins[1:])
