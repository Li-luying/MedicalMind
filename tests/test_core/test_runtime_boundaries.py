"""Runtime edge cases for the tool catalog and LangGraph adapters."""

import json
from unittest.mock import AsyncMock

import pytest

from mediZJ.core import skill_loader
from mediZJ.lgraph.stream_adapter import LangGraphStreamAdapter


def test_skill_discovery_uses_current_project_list(monkeypatch):
    from mediZJ.lgraph import worker

    def tool():
        return "example"

    catalog = [{"name": "sample", "tool_functions": {"sample_tool": tool}}]
    monkeypatch.setattr(skill_loader, "_discovered_cache", catalog)
    monkeypatch.setattr(skill_loader, "_discovered_cache_root", worker._PROJECT_ROOT)
    assert worker._build_skill_index() == {"sample_tool": {"func": tool, "skill_name": "sample"}}


def test_skill_failure_has_actionable_error(tmp_path, monkeypatch):
    scripts = tmp_path / ".claude" / "skills" / "example" / "script"
    scripts.mkdir(parents=True)
    (scripts / "test.py").touch()
    monkeypatch.setattr(skill_loader.importlib.util, "spec_from_file_location", lambda *_: None)
    with pytest.raises(ImportError, match="test.py"):
        skill_loader.load_skill_function("example", "test", "sample", tmp_path)
    with pytest.raises(ImportError, match="test.py"):
        skill_loader.load_functions_from_script("example", ["sample"], tmp_path)


@pytest.mark.asyncio
async def test_stream_adapter_awaits_async_disconnect():
    async def chunks():
        yield "custom", {"event_type": "agent_start", "data": {"name": "a"}}
        yield "custom", {"event_type": "agent_start", "data": {"name": "b"}}

    check = AsyncMock(side_effect=[False, True])
    lines = [json.loads(line) async for line in LangGraphStreamAdapter().adapt_stream(
        chunks(), "s", [], check,
    )]
    assert [item["event"] for item in lines] == ["start", "agent_start"]
    assert check.await_count == 2
