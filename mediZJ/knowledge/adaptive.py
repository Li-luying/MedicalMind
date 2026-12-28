"""一次网页问答内的检索与证据整理，不共享用户查询，不修改原知识库。"""

import asyncio
import copy
from collections.abc import Callable, Coroutine
from typing import Any

from loguru import logger

from mediZJ.core.education_search import (
    index_revision,
    public_query,
    supplemental_search,
)
from mediZJ.knowledge.evidence import evidence_excerpt, plan_followup

Record = dict[str, Any]
Search = Callable[..., Coroutine[Any, Any, Record]]
Key = tuple[object, str, str, int]
_SEARCH_DEFAULTS = {"search_knowledge": 5, "clinical_guideline": 1}
# 只为本地补检留 120 ms，含查询和选段。超时直接使用首轮依据。
_SUPPLEMENT_TIMEOUT = 0.120
_MAX_FOCUS = 160
_MAX_EXCERPT = 1600
_MAX_SOURCES = 6


def add_source(sources: dict[str, Record], ref: Record) -> None:
    """同一文档共用编号，保留不同切片，操作副本而非 Worker 原始结果。"""
    doc = ref["doc_id"]
    existing = sources.setdefault(doc, dict(ref))
    content = ref.get("content") or ""
    body = existing.get("content") or ""
    if content and content not in body:
        existing["content"] = content if body in content else f"{body}\n…\n{content}"


def _excerpts(query: str, refs: list[Record]) -> list[Record]:
    selected = []
    for ref in refs:
        if not isinstance(ref, dict) or not ref.get("doc_id"):
            continue
        text = ref.get("content")
        if not isinstance(text, str) or not text.strip():
            continue
        # 长问题不做词面匹配，仍可保留不需要截断的短原文。
        body = text if len(query) > _MAX_FOCUS else evidence_excerpt(query, text)
        # 不在句中强行截断，无法安全摘录的材料不能作为已核实的来源。
        if body and len(body) <= _MAX_EXCERPT:
            selected.append(
                {
                    **ref,
                    "content": body,
                    "snippet": body[:200] + ("..." if len(body) > 200 else ""),
                }
            )
    return selected


def _finalize(
    query: str, sources: dict[str, Record], conflict: bool, extra: list[Record]
) -> str:
    """限定输入规模，并用最终送给模型的原文检查覆盖。"""
    for ref in extra:
        add_source(sources, ref)
    refs = list(sources.values())
    if len(refs) > _MAX_SOURCES or any(
        len(r.get("content") or "") > _MAX_EXCERPT for r in refs
    ):
        refs = _excerpts(query, refs)
        kept = refs[:_MAX_SOURCES]
        if extra and len(refs) > _MAX_SOURCES:
            # 不改首查前五篇的顺序。最后一个位置优先给覆盖缺失条件的补检依据。
            by_doc = {ref["doc_id"]: ref for ref in refs}
            candidates = [by_doc[r["doc_id"]] for r in extra if r["doc_id"] in by_doc]
            if candidates and (conflict or plan_followup(query, kept)):
                # 多项独立编码可能分布于不同记录。与已保留的前五篇共同检查。
                priority = candidates[0]
                if not conflict:
                    for ref in candidates:
                        if ref not in kept and not plan_followup(
                            query, [*kept[:-1], ref]
                        ):
                            priority = ref
                            break
                if priority not in kept:
                    kept[-1] = priority
        sources.clear()
        for ref in kept:
            add_source(sources, ref)
    if conflict:
        return "conflict"
    remaining = plan_followup(query, list(sources.values()))
    return remaining[0] if remaining else ("retrieved" if sources else "missing")


def _format(query: str, sources: dict[str, Record], status: str) -> Record:
    refs = [dict(ref, index=i) for i, ref in enumerate(sources.values(), 1)]
    answer = "\n\n".join(
        f"【结果 {ref['index']}】（引用编号: [{ref['index']}]，来源: {ref.get('source', '医学知识库')}）\n{ref['content']}"
        for ref in refs
    )
    return {
        "query": query,
        "references": refs,
        "total_found": len(refs),
        "answer": answer or "未查到可引用的原文。",
        "evidence_status": status,
    }


class AdaptiveRetrieval:
    """绑定单个请求的工具注册表，只复用已通过权限校验的知识检索 Skill。"""

    def __init__(self) -> None:
        self.parallel = False
        self.question = ""
        self._tasks: dict[Key, asyncio.Task[Record]] = {}
        self._authorized: dict[str, Search] = {}
        self._parallel_revision: object | None = None
        self.followup_reason: str | None = None

    async def _lookup(
        self, name: str, invoke: Search, query: str, limit: int
    ) -> Record:
        key = (index_revision(), name, query, limit)
        if key not in self._tasks:
            # 单个等待者断开不会取消其他 Worker 的检索，也不重复启动底层同步查询。
            task = asyncio.create_task(invoke(query=query, max_results=limit))
            task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            self._tasks[key] = task
        return copy.deepcopy(await asyncio.shield(self._tasks[key]))

    async def _supplement(
        self,
        name: str,
        plan: tuple[str, str],
        original: str,
        limit: int,
    ) -> list[Record]:
        reason, query = plan
        if (
            self.followup_reason
            or query.strip() == original.strip()
            or not query.strip()
        ):
            return []
        self.followup_reason = reason

        async def collect() -> list[Record]:
            key = (index_revision(), name, query, limit)
            # 与已经完成的 Worker 查询相同时复用，不另发请求。
            if key in self._tasks:
                result = await asyncio.shield(self._tasks[key])
            else:
                result = await self._authorized[name](query=query, max_results=limit)
            if result.get("success") is False or result.get("error"):
                return []
            return await asyncio.to_thread(
                _excerpts, query, result.get("references") or []
            )

        token = public_query.set(None)
        optional = supplemental_search.set(True)
        try:
            return await asyncio.wait_for(collect(), timeout=_SUPPLEMENT_TIMEOUT)
        except Exception as exc:
            logger.warning("补充检索未完成 ({})", type(exc).__name__)
            return []
        finally:
            supplemental_search.reset(optional)
            public_query.reset(token)

    async def search(self, name: str, invoke: Search, params: Record) -> Record:
        query = params.get("query")
        limit = params.get("max_results", _SEARCH_DEFAULTS[name])
        if (
            not isinstance(query, str)
            or not query.strip()
            or type(limit) is not int
            or limit < 1
            or set(params) - {"query", "max_results"}
        ):
            raise ValueError("检索参数无效")
        limit = min(limit, 5)
        revision = index_revision()
        if self.parallel and self._parallel_revision is None:
            self._parallel_revision = revision
        original = await self._lookup(name, invoke, query, limit)
        if original.get("error") or original.get("success") is False:
            return original
        self._authorized[name] = invoke
        # 模型生成的工具参数可能省略人群、并发症或用药限制。单问用原问题再核对。
        focus = (
            self.question
            if 0 < len(self.question) <= _MAX_FOCUS and not self.parallel
            else query
        )
        refs = await asyncio.to_thread(
            _excerpts, focus, original.get("references") or []
        )
        sources: dict[str, Record] = {}
        for ref in refs:
            add_source(sources, ref)
        plan = plan_followup(focus, refs)
        status = plan[0] if plan else ("retrieved" if sources else "missing")
        if plan and not self.parallel and index_revision() is revision:
            extra = await self._supplement(name, plan, query, limit)
            if extra:
                status = await asyncio.to_thread(
                    _finalize, focus, sources, plan[0] == "conflict", extra
                )
        if index_revision() is not revision:
            return _format(query, {}, "missing")
        return _format(query, sources, status)

    async def complete_swarm(
        self,
        question: str,
        sources: dict[str, Record],
        answers: list[str],
    ) -> str:
        """汇总时再看分支之间的冲突。没有本轮已授权的检索就不额外启用工具。"""
        revision = self._parallel_revision
        plan, disagreement = await asyncio.gather(
            asyncio.to_thread(plan_followup, question, list(sources.values())),
            asyncio.to_thread(
                plan_followup, question, [{"content": text} for text in answers if text]
            ),
        )
        if disagreement and disagreement[0] == "conflict":
            plan = disagreement
        extra = []
        if plan and self._authorized and index_revision() is revision:
            name = (
                "search_knowledge"
                if "search_knowledge" in self._authorized
                else "clinical_guideline"
            )
            extra = await self._supplement(name, plan, question, _SEARCH_DEFAULTS[name])
        status = await asyncio.to_thread(
            _finalize, question, sources, bool(plan and plan[0] == "conflict"), extra
        )
        if revision is not None and index_revision() is not revision:
            sources.clear()
            return "missing"
        return status
