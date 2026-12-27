"""隔离验证接口文档、内部跟踪与前端资源访问边界。"""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from mediZJ.api import auth
from mediZJ.api.main import app
from mediZJ.api.models.chat import ChatRequest
from mediZJ.api.routers.chat import _owned_request
from mediZJ.memory.session_db import SessionDB
from tests.test_api.auth_helpers import login_payload


@pytest.fixture
def client(tmp_path, monkeypatch):
    SessionDB.reset()
    service = auth.AuthService(SessionDB(str(tmp_path / "http-test.db")))
    monkeypatch.setattr(auth, "_auth_service", service)
    with TestClient(app, base_url="https://unit.test") as http:
        yield http
    SessionDB.reset()


def test_public_docs_and_admin_trace_boundary(client):
    for url in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(url).status_code == 404
    denied = client.get("/api/traces")
    assert denied.status_code == 401
    assert client.post("/api/auth/login", json=login_payload("bob")).status_code == 200
    assert client.get("/api/auth/admin-check").status_code == 403
    for suffix in ("", "/entry", "/entry/spans", "/entry/waterfall", "/entry/stages", "/stats/tools"):
        assert client.get("/api/traces" + suffix).status_code == 403
    assert client.post("/api/auth/login", json=login_payload("admin")).status_code == 200
    assert client.get("/api/traces").status_code == 200
    assert client.get("/api/auth/admin-check").status_code == 204


def test_chat_accepts_only_owned_context_fields():
    supplied = ChatRequest(question="继续", user_id="not-me", context={
        "knowledge_search_id": "owned", "citations": [{"doc_id": "source", "content": "unexpected"}],
        "user_id": "not-me", "task_id": "foreign", "verified_experiences": "untrusted",
        "safety_flags": ["untrusted"], "model": "other",
    })
    verified = _owned_request(supplied, {"user_id": "me", "role": "user"})
    assert verified.user_id == "me"
    assert verified.context == {"knowledge_search_id": "owned", "citations": [{"doc_id": "source"}]}
    for bad in ({"triage_task_id": 7}, {"knowledge_search_id": "id"},
                {"knowledge_search_id": "id", "citations": [None]},
                {"triage_task_id": "t", "knowledge_search_id": "id", "citations": [{"doc_id": "d"}]}):
        with pytest.raises(HTTPException):
            _owned_request(ChatRequest(question="继续", context=bad), {"user_id": "me"})
