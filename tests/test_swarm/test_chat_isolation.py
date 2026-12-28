"""网页工具目录不能因暂缓功能而在普通问答里启用外部抓取。"""

from unittest.mock import Mock

from mediZJ.swarm import swarm_coordinator as sc


async def test_reviewed_chat_keeps_web_tools_out_of_catalog_and_dispatch(monkeypatch):
    for name in (
        "PersonalProfile",
        "LongTermMemory",
        "SessionSummaryManager",
        "ShortTermMemory",
    ):
        monkeypatch.setattr(sc, name, Mock())
    coordinator = sc.SwarmCoordinator(
        llm_client=Mock(), review_answers=True, defer_medical=True
    )
    assert coordinator.temporary_history is None
    coordinator.prepare_medical()
    registry = coordinator._tool_registry
    assert registry.get("clinical_guideline") and registry.get("search_knowledge")
    assert not registry.get("deep_research")
    assert not (await registry.execute("activate_skill", name="deep-research"))[
        "success"
    ]
    for role in ("consultation_agent", "diagnostic_agent", "research_agent"):
        worker = coordinator.get_worker(role)
        assert "deep-research" not in worker.get_base_system_prompt_stable()
        assert "clinical-guideline" in worker._format_skills_catalog()
        assert not (await worker.execute_tool("deep_research", {"query": "样例"}))[
            "success"
        ]
    assert coordinator.personal_profile.to_text.called
