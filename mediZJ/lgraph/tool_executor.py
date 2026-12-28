"""
LangGraph 工具执行节点

替代 AgentLoop 中工具调用的执行逻辑。
不同于 LangGraph 内置 ToolNode（仅支持同步工具），这里：
- 逐一异步执行工具（保持与当前行为一致的串行执行）
- 集成 activate_skill 状态更新（设置 active_skill）
- 集成 ConstraintValidator 约束验证
- 收集知识库 references（doc_id 去重）
- 按当前逻辑计入/不计入 tool_call_count
"""
import asyncio
import json
from contextlib import nullcontext
from typing import Dict, Any, List, Optional, Callable
from loguru import logger

from mediZJ.lgraph.agent_state import AgentState
from mediZJ.lgraph.tool_registry import ToolRegistry, is_education_lookup
from mediZJ.knowledge.evidence import evidence_excerpt

# 约束验证（可选）
try:
    from mediZJ.constraints.validator import get_shared_validator
    CONSTRAINTS_ENABLED = True
except ImportError:
    CONSTRAINTS_ENABLED = False

# Trace
try:
    from mediZJ.trace.context import traced_span
    from mediZJ.trace.models import SpanType
    TRACE_AVAILABLE = True
except ImportError:
    TRACE_AVAILABLE = False


# ---- Tool Call 数据结构（轻量内部表示） ----

# 不消耗 Worker 工具调用配额的系统交互工具（激活技能 / 前端问卷）
_NON_COUNTED_TOOLS = frozenset({"activate_skill"})


def _model_tool_result(name: str, result: Any, focus: str = "") -> Any:
    """仅压缩发给模型的知识库载荷。完整引用仍由事件、会话和界面使用。"""
    if not isinstance(result, dict) or name not in ("search_knowledge", "clinical_guideline"):
        return result
    answer, refs = result.get("answer"), result.get("references")
    if not isinstance(answer, str) or not answer or not isinstance(refs, list):
        return result

    if "evidence_status" in result:
        # 编号、出处和摘录已在 answer 中。全文、评分和文件名只留在服务端引用对象。
        return {
            "answer": answer,
            "evidence_status": result["evidence_status"],
            "total_found": len(refs),
        }

    if focus and refs and not result.get("error") and result.get("success") is not False:
        # 经典检索仍使用原排名和原编号。并行分支只分析相关原文，不能截断的资料沿用原载荷。
        passages = []
        for ref in refs:
            if not isinstance(ref, dict) or type(ref.get("index")) is not int:
                break
            content = ref.get("content")
            excerpt = evidence_excerpt(focus, content) if isinstance(content, str) else ""
            if not excerpt:
                break
            passages.append({
                "index": ref["index"], "type": ref.get("type", ""),
                "disease": ref.get("disease", ""), "content": excerpt,
            })
        else:
            return {"references": passages, "total_found": len(passages)}

    def compact(ref: Any) -> Any:
        if not isinstance(ref, dict):
            return ref
        content = ref.get("content")
        if not isinstance(content, str) or not content or content not in answer:
            return ref
        metadata = ref.copy()
        del metadata["content"]
        snippet = ref.get("snippet")
        if isinstance(snippet, str) and content.startswith(snippet.removesuffix("...")):
            del metadata["snippet"]
        return metadata

    return {**result, "references": [compact(ref) for ref in refs]}


class _ToolCall:
    """LLM 返回的单个工具调用"""
    __slots__ = ('id', 'name', 'arguments')

    def __init__(self, id: str, name: str, arguments: Dict[str, Any]):
        self.id = id
        self.name = name
        self.arguments = arguments


def _extract_tool_calls(last_message) -> List[_ToolCall]:
    """从最后一条 assistant 消息中提取 tool_calls（兼容 LangChain AIMessage 和 dict）"""
    # LangChain AIMessage 对象（add_messages reducer 转换后）
    if hasattr(last_message, 'tool_calls') and not isinstance(last_message, dict):
        raw_calls = getattr(last_message, 'tool_calls', []) or []
        result = []
        for tc in raw_calls:
            if isinstance(tc, dict):
                result.append(_ToolCall(
                    id=tc.get("id", ""),
                    name=tc.get("name", ""),
                    arguments=tc.get("args", {}) if "args" in tc else tc.get("arguments", {}),
                ))
            else:
                result.append(_ToolCall(
                    id=getattr(tc, 'id', ''),
                    name=getattr(tc, 'name', ''),
                    arguments=getattr(tc, 'args', {}) if hasattr(tc, 'args') else getattr(tc, 'arguments', {}),
                ))
        return result

    # 普通 dict 格式
    tool_calls_data = last_message.get("tool_calls", []) if isinstance(last_message, dict) else []
    if not tool_calls_data:
        return []

    result = []
    for tc in tool_calls_data:
        func_data = tc.get("function", {})
        name = func_data.get("name", "")
        try:
            raw_args = func_data.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = None

        result.append(_ToolCall(
            id=tc.get("id", ""),
            name=name,
            arguments=args,
        ))
    return result


# ---- 工具执行节点工厂 ----

def make_tool_execution_node(
    tool_registry: ToolRegistry,
    validator: Optional[Any] = None,
    on_tool_step: Optional[Callable] = None,
    max_tool_calls: Optional[int] = None,
    compact_knowledge: bool = False,
):
    """
    创建工具执行节点函数

    这个节点替代 AgentLoop 中以下逻辑：
    - 遍历 llm_response.tool_calls
    - 约束验证 (ConstraintValidator.validate_tool_call)
    - tool_call_count 计数（activate_skill 不计入）
    - agent.execute_tool() → ToolRegistry.execute()
    - 收集 references（doc_id 去重）

    Args:
        tool_registry: 工具注册中心
        validator: ConstraintValidator 实例（可选）
        on_tool_step: 工具步骤回调（可选，用于流式事件）

    Returns:
        async node function: (state: AgentState) -> dict
    """
    _validator = validator
    if _validator is None and CONSTRAINTS_ENABLED:
        _validator = get_shared_validator()

    async def tool_execution_node(state: AgentState) -> dict:
        """执行工具调用，返回状态更新"""
        messages = state.get("messages", [])
        if not messages:
            return {}

        last_message = messages[-1]
        tool_calls = _extract_tool_calls(last_message)
        if not tool_calls:
            return {}

        agent_id = state.get("agent_id", "unknown")
        tool_call_count = state.get("tool_call_count", 0)
        collected_refs: Dict[str, Dict] = {
            ref.get("doc_id", str(i)): ref
            for i, ref in enumerate(state.get("references", []))
        }
        active_skill = state.get("active_skill")
        tool_results = []

        limit = max_tool_calls if max_tool_calls is not None else state.get("max_tool_calls")

        for tc in tool_calls:
            # 约束验证
            if _validator:
                validation = _validator.validate_tool_call(agent_id, tc.name)
                if not validation.get("valid"):
                    logger.warning(f"约束警告 [{tc.name}]: {validation.get('reason')}")

            # 模型可能在同一条回复中发起多个调用。未执行的调用也要配对返回。
            result: Any
            counted = tc.name not in _NON_COUNTED_TOOLS
            if counted and limit is not None and tool_call_count >= limit:
                result = {"success": False, "error": "本轮工具调用已达上限"}
            elif not isinstance(tc.arguments, dict):
                result = {"success": False, "error": "工具参数格式错误"}
            elif not tool_registry.is_visible(tc.name, active_skill, agent_id):
                result = {"success": False, "error": "当前工具不可用"}
            else:
                if counted:
                    tool_call_count += 1
                try:
                    with (traced_span(SpanType.TOOL, name=tc.name) if TRACE_AVAILABLE else nullcontext()):
                        if (
                            isinstance(tool_registry, ToolRegistry)
                            and tc.id == "call_knowledge" and tc.name == "search_knowledge"
                            and limit == 1 and is_education_lookup(state)
                            and tc.arguments == {"query": state.get("question")}
                        ):
                            result = await tool_registry.execute_education(state["question"])
                        else:
                            result = await tool_registry.execute(tc.name, **tc.arguments)
                except Exception as exc:
                    logger.error("工具执行异常 [{}] ({})", tc.name, type(exc).__name__)
                    result = {"success": False, "error": "工具执行失败", "tool": tc.name}

            # 收集知识库引用
            if (isinstance(result, dict) and result.get("success") is not False
                    and not result.get("error") and "references" in result):
                for ref in result.get("references") or []:
                    if not isinstance(ref, dict):
                        continue
                    doc_id = ref.get("doc_id", "")
                    if doc_id and doc_id not in collected_refs:
                        collected_refs[doc_id] = ref

            # ---- activate_skill 特殊处理 ----
            if tc.name == "activate_skill" and isinstance(result, dict):
                if result.get("success"):
                    # 从 tool_registry 获取 Skill 的指令正文
                    skill_name = tc.arguments.get("name", "")
                    instructions = tool_registry.get_skill_instructions(skill_name)
                    tool_names = tool_registry.get_skill_tool_names(skill_name)

                    # 更新 active_skill（写入 state）
                    active_skill = skill_name

                    # 向 tool_result 注入指令正文（保持 KV cache 优化）
                    result["instructions"] = instructions or ""
                    result["available_tools"] = tool_names
                    result["description"] = (
                        f"Skill '{skill_name}' 已激活，{len(tool_names)} 个工具可用"
                    )

                    logger.info(f"Skill 激活: {skill_name} → {len(tool_names)} 个工具可见")

            # 工具步骤回调（流式事件）
            if on_tool_step:
                result_str = str(result)
                metrics = {}
                if tc.name == "search_knowledge" and isinstance(result, dict):
                    if isinstance(result.get("references"), list):
                        metrics["hit_count"] = len(result["references"])
                on_tool_step(
                    tool_name=tc.name,
                    arguments=tc.arguments if isinstance(tc.arguments, dict) else {},
                    result=result_str[:500],
                    **metrics,
                    iteration=state.get("iteration", 0),
                    success=not isinstance(result, dict) or (result.get("success") is not False and not result.get("error")),
                )

            # 生成与 assistant.tool_calls 配对的 tool 消息
            if compact_knowledge and tc.name in ("clinical_guideline", "search_knowledge"):
                query = tc.arguments.get("query") if isinstance(tc.arguments, dict) else None
                question = state.get("question") or ""
                focus = f"{question} {query}" if query and query != question else question
                payload = await asyncio.to_thread(_model_tool_result, tc.name, result, focus)
            else:
                payload = _model_tool_result(tc.name, result)
            tool_results.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": tc.name,
                "content": json.dumps(payload, ensure_ascii=False, default=str),
            })

        # 整理引用列表
        # 已有编号与工具正文一一对应，去重后也不能擅自填补空号或修改原始结果。
        reference_list = list(collected_refs.values())
        indexes = [ref.get("index") for ref in reference_list]
        if all(type(i) is int and i > 0 for i in indexes) and len(set(indexes)) == len(indexes):
            reference_list.sort(key=lambda ref: ref["index"])
        else:
            reference_list = [dict(ref, index=i) for i, ref in enumerate(reference_list, 1)]

        return {
            "messages": tool_results,
            "tool_call_count": tool_call_count,
            "active_skill": active_skill,
            "references": reference_list,
        }

    return tool_execution_node
