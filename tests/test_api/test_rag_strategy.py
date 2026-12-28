"""管理员检索策略接口、授权和本机文件持久化。"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from mediZJ.api import auth
from mediZJ.api.main import app
from mediZJ.api.services import rag_strategy
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import login_payload

URL = "/api/knowledge/rag-strategy"


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    directory = tmp_path / "rag"
    monkeypatch.setattr(rag_strategy, "_DIRECTORY", directory)
    return directory / "strategy.json"


@pytest.fixture
def client(tmp_path, monkeypatch):
    SessionDB.reset()
    db = SessionDB(str(tmp_path / "auth.db"))
    monkeypatch.setattr(auth, "_auth_service", auth.AuthService(db))
    # 不运行 lifespan，避免启动评测或其他后台服务。
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()
        SessionDB.reset()


@pytest.fixture
def admin(client):
    assert client.post("/api/auth/login", json=login_payload("admin")).status_code == 200
    return client


def test_admin_switches_persistent_strategy(admin, settings):
    response = admin.get(URL)
    assert response.json() == {"strategy": "classic"}
    assert "no-store" in response.headers["Cache-Control"]
    assert not settings.parent.exists()

    for strategy in ("adaptive", "classic"):
        body = {"strategy": strategy}
        saved = admin.put(URL, json=body)
        assert saved.status_code == 200
        assert saved.json() == body == admin.get(URL).json()
        assert json.loads(settings.read_text()) == body
    assert not settings.parent.stat().st_mode & 0o077
    assert not settings.stat().st_mode & 0o077


def test_anonymous_and_non_admin_cannot_read_or_change_strategy(client):
    rag_strategy.set_strategy("adaptive")
    for status in (401, 403):
        if status == 403:
            assert client.post(
                "/api/auth/login", json=login_payload("normal_user")
            ).status_code == 200
        spoof = {"X-Role": "admin", "X-User-Id": "admin"}
        assert client.get(URL, headers=spoof).status_code == status
        response = client.put(URL, json={"strategy": "classic"}, headers=spoof)
        assert response.status_code == status
        assert "adaptive" not in response.text
        assert rag_strategy.get_strategy() == "adaptive"


def test_strict_validation_does_not_modify_existing_strategy(admin):
    rag_strategy.set_strategy("adaptive")
    for body in (
        {}, "classic", {"strategy": True}, {"strategy": None},
        {"strategy": "CLASSIC"}, {"strategy": " classic"},
        {"strategy": "classic", "role": "admin"}, {"strategy": "../something"},
    ):
        assert admin.put(URL, json=body).status_code == 422
    with pytest.raises(ValueError):
        rag_strategy.set_strategy("unknown")
    assert rag_strategy.get_strategy() == "adaptive"


def test_corrupt_strategy_is_reported_and_can_be_repaired(admin, settings):
    rag_strategy.set_strategy("adaptive")
    for data in (b"broken", b"\xff", b"x" * 1025, b'{"strategy":"bad-secret"}'):
        settings.write_bytes(data)
        response = admin.get(URL)
        assert response.status_code == 503
        assert "bad-secret" not in response.text
        assert str(settings) not in response.text
        assert settings.read_bytes() == data
    assert admin.put(URL, json={"strategy": "classic"}).status_code == 200
    assert rag_strategy.get_strategy() == "classic"


def test_failed_replace_preserves_last_good_value(admin, settings, monkeypatch):
    rag_strategy.set_strategy("adaptive")

    def fail_replace(*_):
        raise OSError("private-path")

    monkeypatch.setattr(rag_strategy.os, "replace", fail_replace)
    response = admin.put(URL, json={"strategy": "classic"})
    assert response.status_code == 503
    assert "private-path" not in response.text
    assert rag_strategy.get_strategy() == "adaptive"
    assert list(settings.parent.iterdir()) == [settings]


@pytest.mark.parametrize("obstacle", ["link", "public", "directory"])
def test_refuses_unsafe_storage(settings, tmp_path, obstacle):
    target = tmp_path / "outside.json"
    target.write_text('{"strategy":"adaptive"}')
    settings.parent.mkdir(mode=0o700)
    if obstacle == "link":
        settings.symlink_to(target)
    elif obstacle == "public":
        settings.parent.chmod(0o755)
    else:
        settings.mkdir()
    with pytest.raises(rag_strategy.StrategyUnavailableError):
        rag_strategy.get_strategy()
    with pytest.raises(rag_strategy.StrategyUnavailableError):
        rag_strategy.set_strategy("classic")
    assert target.read_text() == '{"strategy":"adaptive"}'


def test_fresh_worker_reads_saved_value_and_updates_parent(settings):
    rag_strategy.set_strategy("adaptive")
    subprocess.run(
        [
            sys.executable, "-c",
            "import sys\n"
            "from pathlib import Path\n"
            "from mediZJ.api.services import rag_strategy as store\n"
            "store._DIRECTORY = Path(sys.argv[1])\n"
            "assert store.get_strategy() == 'adaptive'\n"
            "store.set_strategy('classic')",
            str(settings.parent),
        ],
        timeout=15, check=True,
    )
    assert rag_strategy.get_strategy() == "classic"


def test_concurrent_saves_only_expose_complete_settings(settings):
    def save_and_read(i):
        requested = "adaptive" if i % 2 else "classic"
        assert rag_strategy.set_strategy(requested) == requested
        return rag_strategy.get_strategy()

    with ThreadPoolExecutor(max_workers=6) as workers:
        results = list(workers.map(save_and_read, range(36)))
    assert set(results) <= {"classic", "adaptive"}
    assert list(settings.parent.iterdir()) == [settings]
