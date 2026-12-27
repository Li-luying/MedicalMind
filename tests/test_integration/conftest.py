"""每个测试独占事件循环，禁止用真实 Mem0 写入合成病例。"""
import pytest_asyncio


@pytest_asyncio.fixture(autouse=True)
async def isolate_background_work(monkeypatch):
    from mediZJ.core.llm_client import close_shared_llm_clients
    from mediZJ.memory.short_term import ShortTermMemory
    from mediZJ.swarm.swarm_coordinator import shutdown_memory_saves

    # 部分依赖在 import 时自动加载 .env，不能假定调用 pytest 前已清理环境。
    monkeypatch.setenv("MEM0_API_KEY", "")
    monkeypatch.setenv("SHORT_TERM_MEMORY_STORAGE", "memory")
    monkeypatch.setattr(ShortTermMemory, "_instance", None)
    try:
        yield
    finally:
        await shutdown_memory_saves(grace_seconds=0)
        memory = ShortTermMemory._instance
        if memory is not None:
            await memory.shutdown()
        await close_shared_llm_clients()
