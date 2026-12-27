"""运营统计必须基于全部记录，不读取或推测对话内容。"""

import sqlite3

import pytest

from mediZJ.api.services import dashboard_service, knowledge_service, session_service
from mediZJ.memory.session_db import SessionDB


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(SessionDB, "_instance", None)
    db = SessionDB(str(tmp_path / "sample.db"))
    monkeypatch.setattr(session_service, "_db", db)
    monkeypatch.setattr(dashboard_service, "get_knowledge_base_size", lambda: 12)
    yield db
    db.close()


def test_stats_past_first_page_are_scoped_to_user_and_unique_per_session(dashboard):
    db = dashboard
    with db.transaction():
        for i in range(201):
            db.save_turn(f"s{i}", 0, {}, {"total_tokens": 1}, "alice")
        for i in (0, 1):
            db.save_turn("team", i, {}, {
                "mode": "swarm", "agents_involved": ["first", "second", "first"],
                "parallel_efficiency": 0.71, "information_coverage": 0.8,
                "redundancy": 0.12, "total_time": 2 + i, "total_tokens": 25,
            }, "alice")
        db.save_turn("other", 0, {}, {"total_tokens": 44, "agents_involved": ["third"]}, "bob")
    stats = dashboard_service.get_dashboard_stats("alice")
    assert stats.total_sessions == 202 and stats.total_messages == 406
    assert stats.swarm_sessions == 1 and stats.single_sessions == 201
    assert stats.total_tokens == 251
    assert stats.avg_response_time == 2.5
    assert stats.agents_usage == {"first": 1, "second": 1}
    assert len(stats.recent_sessions) == 10
    assert stats.recent_sessions[0].parallel_efficiency == stats.avg_parallel_efficiency == 0.71
    assert stats.avg_information_coverage == 0.8 and stats.avg_redundancy == 0.12
    assert dashboard_service.get_dashboard_stats().total_sessions == 203
    assert dashboard_service.get_dashboard_stats("empty").total_sessions == 0


def test_unavailable_source_is_different_from_an_empty_database(dashboard, monkeypatch):
    def offline(*_args, **_kwargs):
        raise sqlite3.OperationalError("offline")

    monkeypatch.setattr(knowledge_service, "MedicalKnowledgeBase", offline)
    assert knowledge_service.get_knowledge_base_size() is None
    monkeypatch.setattr(dashboard, "list_sessions", offline)
    with pytest.raises(sqlite3.OperationalError):
        session_service.list_sessions()
