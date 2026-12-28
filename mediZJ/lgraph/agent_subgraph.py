"""
AgentSubGraph — 替代 AgentLoop.run() 的 LangGraph 子图

将 AgentLoop 的 Think-Act-Observe while 循环映射为 LangGraph 状态图：
- prepare_messages → llm_call → 条件路由
  - tools → tool_execution → 回到 llm_call（循环）
  - force_answer → force_answer → END
  - done → END

每个 Worker Agent 独立运行一个 AgentSubGraph 实例。
子图不含 interrupt/checkpoint：问卷澄清仅由主图 clarify 阶段（LeadAgent）负责。
"""
import json
import asyncio
import time
from typing import Dict, Any, List, Optional, Callable
from loguru import logger

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph

from langchain_core.messages import convert_to_openai_messages

from mediZJ.lgraph.agent_state import AgentState
from mediZJ.lgraph.evidence_tasks import collect_excerpts, prepare_lookup
from mediZJ.lgraph.tool_registry import ToolRegistry, default_skill_prompt, is_education_lookup
from mediZJ.lgraph.tool_executor import make_tool_execution_node, _extract_tool_calls
from mediZJ.core.llm_client import LLMResponse, ToolCall
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.core.stream_token_router import FINAL_MARKER, StreamTokenRouter, strip_final_marker


_CHINESE_REASONING_REMINDER = (
    "## 本轮语言约束\n"
    "你必须使用中文进行本轮的内部分析、reasoning content、工具选择和最终回答。"
    "即使上一条 Skill 指令或工具结果使用英文，也不得改用英文思考。"
    "仅工具名、Skill 名、药品名和必要的专有名词可保留原文。"
)

def build_agent_subgraph(
    worker,                         # Worker 实例（持有 LLMClient、流式回调等）
    tool_registry: ToolRegistry,
    max_iterations: int = 10,
    max_tool_calls: int = 2,
    on_thinking: Optional[Callable] = None,
    on_tool_step: Optional[Callable] = None,
    on_thinking_done: Optional[Callable] = None,
    on_content_token: Optional[Callable] = None,
    on_progress: Optional[Callable[[str], None]] = None,
) -> CompiledStateGraph:
    """
    为给定 Worker 构建 LangGraph 子图

    Args:
        worker: Worker 实例（替代旧 BaseAgent）
        tool_registry: 工具注册中心
        max_iterations: 最大迭代次数
        max_tool_calls: 最大工具调用次数（activate_skill 不计入）
        on_thinking: thinking 回调
        on_tool_step: 工具步骤回调
        on_thinking_done: 推理轮次结束回调
        on_content_token: 内容 token 回调
        on_progress: 对外可见的真实执行节点

    Returns:
        编译后的 CompiledStateGraph
    """
    parallel_analysis = getattr(worker, "parallel_analysis", False) is True
    # 工具执行节点
    _tool_execution_node = make_tool_execution_node(
        tool_registry=tool_registry,
        max_tool_calls=max_tool_calls,
        on_tool_step=on_tool_step,
        compact_knowledge=parallel_analysis,
    )

    if getattr(worker, "evidence_only", False) is True:
        if max_tool_calls != 1:
            raise ValueError("evidence tasks require one tool call")

        def lookup(state: AgentState) -> dict:
            return prepare_lookup(worker, tool_registry, state)

        graph = StateGraph(AgentState)
        graph.add_node("prepare_lookup", lookup)
        graph.add_node("tool_execution", _tool_execution_node)
        graph.add_node("collect_excerpts", collect_excerpts)
        graph.add_edge(START, "prepare_lookup")
        graph.add_conditional_edges(
            "prepare_lookup", lambda s: END if s.get("error") else "tool_execution",
        )
        graph.add_edge("tool_execution", "collect_excerpts")
        graph.add_edge("collect_excerpts", END)
        return graph.compile()

    # ===== 节点函数 =====

    async def _prepare_messages(state: AgentState) -> dict:
        """初始化消息历史（替代 AgentLoop._initialize_messages）"""
        messages = []

        # 系统提示词（稳定版本，不含 Skill 指令，用于 KV cache 前缀）
        system_prompt = worker.get_base_system_prompt_stable()
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 默认 Skill 预激活：把指令正文放进前缀，首轮 LLM 即可见其工具，
        # 省掉一次纯 activate_skill 的 LLM 往返。
        default_skill, skill_instructions = default_skill_prompt(tool_registry, worker)
        if skill_instructions:
            messages.append({
                "role": "system",
                "content": f"## 技能说明：{default_skill}\n{skill_instructions}",
            })

        # 用户档案
        user_context = worker.user_context
        if user_context:
            messages.append({"role": "system", "content": f"## 用户档案\n{user_context}"})

        # 本轮问卷答案不写入 Worker 子会话历史，作为显式上下文注入，
        # 避免 Worker 只看到原始问题而丢失澄清阶段收集的关键信息。
        collected_info = state.get("collected_info", "")
        if collected_info:
            messages.append({
                "role": "system",
                "content": f"## 本轮已确认的用户信息\n{collected_info}",
            })

        # 历史对话（短期记忆）
        session_id = state.get("session_id", "")
        sub_session_id = state.get("sub_session_id", "")
        effective_id = sub_session_id or session_id

        # 最近对话由 Supervisor 显式注入：Worker 子会话 id 形如
        # "session:agent:task"，无法从短期记忆按会话取到主会话历史，
        # 追问轮的指代对象必须靠这段上下文才能解析。
        recent_history = state.get("recent_history") or []
        if recent_history:
            # 只保留正文和真实角色，换行等由 JSON 转义，避免正文里的角色标记变成一条新记录。
            history_rows = [
                {"role": m["role"], "content": m["content"]}
                for m in recent_history[-5:]
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str) and m["content"].strip()
            ]
            if history_rows:
                rule = PromptLoader.load("memory/history_sources.j2")
                history_text = json.dumps(history_rows, ensure_ascii=False, separators=(",", ":"))
                messages.append({
                    "role": "system",
                    "content": f"## 最近对话（用于理解指代与追问）\n{rule}\n{history_text}",
                })

        # 用户输入：优先使用子任务描述，但若存在原始问题（含图片分析文本），作为上下文附加
        subtask_desc = state.get("subtask_description") or ""
        original_question = state.get("question", "")
        if original_question and subtask_desc and original_question != subtask_desc:
            question = f"## 背景信息（由系统提供）\n{original_question}\n\n## 当前任务\n{subtask_desc}"
        else:
            question = subtask_desc or original_question or ""
        user_input = worker.format_user_input({
            "question": question,
            "subtask_id": state.get("subtask_id", ""),
            "subtask_type": state.get("subtask_type", ""),
            "session_id": effective_id,
        })

        messages.append({"role": "user", "content": user_input})

        # 记录用户消息到短期记忆
        if (worker.short_term_memory
                and session_id):
            await worker.short_term_memory.add_message(
                session_id=effective_id,
                role="user",
                content=user_input,
            )

        logger.info(
            f"[AgentSubGraph] messages prepared: {len(messages)} messages "
            f"(agent={state.get('agent_id', 'unknown')})"
        )

        return {
            "messages": messages,
            "iteration": 0,
            "tool_call_count": 0,
            "max_tool_calls": max_tool_calls,
            "force_answer": False,
            "active_skill": default_skill,
            "completed": False,
            "message_count": 1,  # user message counted
        }

    async def _llm_call(state: AgentState) -> dict:
        """LLM 调用节点（替代 AgentLoop 中的 chat_with_tools 调用）"""
        iteration = state.get("iteration", 0) + 1

        # 检查是否达到最大迭代次数
        if iteration > max_iterations:
            logger.warning(f"达到最大迭代次数 {max_iterations}，强制收尾")
            return {
                "iteration": iteration,
                "force_answer": True,
            }

        # 根据 active_skill 过滤可见工具
        active_skill = state.get("active_skill")
        visible_tools = tool_registry.get_visible_tools(
            active_skill, agent_id=state.get("agent_id"),
        )

        messages = state.get("messages", [])

        # 将 LangChain 消息对象转换为 OpenAI API 格式（add_messages reducer 会将 dict 转为 BaseMessage）
        messages = convert_to_openai_messages(messages)

        # Skill 激活后的英文 instructions 会出现在消息尾部，可能覆盖初始
        # system prompt 中的中文约束。每轮调用前在最后再注入一次，不写入状态历史。
        messages.append({"role": "system", "content": _CHINESE_REASONING_REMINDER})

        # 流式或非流式 LLM 调用
        use_streaming = bool(on_thinking or on_content_token)

        # 独立科普请求的唯一检索参数就是完整问题。在正常工具执行节点中
        # 完成权限、计数、异常和引用处理，不再为选择同一工具等一次模型。
        direct_lookup = (
            iteration == 1 and max_tool_calls == 1
            and (is_education_lookup(state) or getattr(worker, "direct_knowledge", False) is True)
            and (getattr(worker, "allowed_skills", None) is None or active_skill in worker.allowed_skills)
            and tool_registry.is_visible("search_knowledge", active_skill, state.get("agent_id"))
        )
        started_at = time.monotonic()
        router = None
        try:
            if direct_lookup:
                if on_progress:
                    on_progress("search")
                if on_thinking:
                    on_thinking(content="正在检索相关医学知识。", iteration=iteration)
                llm_response = LLMResponse(
                    content=None, finish_reason="tool_calls",
                    tool_calls=[ToolCall("call_knowledge", "search_knowledge", {"query": state["question"]})],
                )
            elif use_streaming:
                gated = bool(visible_tools and on_content_token)
                if gated:
                    messages.append({
                        "role": "system",
                        "content": PromptLoader.render("lgraph/stream_answer.j2", marker=FINAL_MARKER),
                    })
                router = StreamTokenRouter(
                    require_final_marker=gated,
                    on_think=lambda token: (
                        on_thinking and on_thinking(content=token, iteration=iteration)
                    ),
                    on_content=lambda token: (
                        on_content_token and on_content_token(token)
                    ),
                )

                llm_response = await worker.llm_client.chat_with_tools_stream(
                    messages=messages,
                    tools=visible_tools if visible_tools else None,
                    tool_choice="auto",
                    temperature=worker.config.get('temperature', 0.7),
                    # 工具尚未决定时不把中间草稿当作正文。无工具时直接透传。
                    on_content_token=router.on_content_token if visible_tools else on_content_token,
                    on_reasoning_token=router.on_reasoning_token,
                    on_tools_detected=router.on_tools_detected,
                )

                if gated and not llm_response.has_tool_calls() and not router.tools_detected:
                    llm_response.content = strip_final_marker(llm_response.content or "")
                    if not router.content_started and llm_response.content and on_content_token:
                        # 旧模型不识别标记。等确认没有工具，才可使用最终正文。
                        on_content_token(llm_response.content)
            else:
                llm_response = await worker.llm_client.chat_with_tools_retry(
                    messages=messages,
                    tools=visible_tools if visible_tools else None,
                    tool_choice="auto",
                    temperature=worker.config.get('temperature', 0.7),
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if router and router.content_started:
                raise
            logger.error("LLM 调用异常 (iteration={}): {}", iteration, type(e).__name__)
            return {
                "iteration": iteration,
                "completed": True,
                "error": str(e),
                "final_answer": "抱歉，系统在处理您的问题时遇到了问题。请稍后重试。",
            }

        # 累加 token 用量
        usage = state.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        if llm_response.usage:
            usage["prompt_tokens"] += llm_response.usage.get("prompt_tokens", 0)
            usage["completion_tokens"] += llm_response.usage.get("completion_tokens", 0)
            usage["total_tokens"] += llm_response.usage.get("total_tokens", 0)

        if parallel_analysis and (
            llm_response.finish_reason not in ("stop", "tool_calls") or llm_response.malformed_tool_text
        ):
            return {"completed": True, "error": "incomplete", "usage": usage}

        # 构建 assistant 消息
        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": llm_response.content or None,
        }

        if llm_response.has_tool_calls():
            # 添加 tool_calls 到消息
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                    },
                }
                for tc in llm_response.tool_calls
            ]

        # 记录到短期记忆
        if (worker.short_term_memory
                and state.get("session_id")):
            effective_id = state.get("sub_session_id") or state.get("session_id")
            stm_content = f"调用工具：{', '.join(tc.name for tc in llm_response.tool_calls)}" \
                if llm_response.has_tool_calls() else (llm_response.content or "")
            await worker.short_term_memory.add_message(
                session_id=effective_id,
                role="assistant",
                content=stm_content[:500],
            )

        # Thinking done 回调
        if on_thinking_done:
            on_thinking_done(iteration=iteration, elapsed_seconds=round(time.monotonic() - started_at, 2))

        msg_count = state.get("message_count", 0) + 1

        return {
            "messages": [assistant_msg],
            "iteration": iteration,
            "usage": usage,
            "message_count": msg_count,
        }

    async def _finalize_answer_node(state: AgentState) -> dict:
        """从最后一条 assistant 消息提取最终回答（正常结束路径）"""
        messages = state.get("messages", [])
        if not messages:
            return {"final_answer": "", "completed": True}

        content = _extract_assistant_content(messages[-1])

        iteration = state.get("iteration", 0)
        usage = state.get("usage", {})
        references = state.get("references", [])
        msg_count = state.get("message_count", 0)

        # 尾部不是 assistant 消息（如工具结果）→ 不得用其内容当正文
        if content is None:
            return {
                "final_answer": state.get("final_answer", ""),
                "completed": True,
                "message_count": msg_count,
            }

        result = {
            "answer": content,
            "iterations": iteration,
            "agent_id": state.get("agent_id", ""),
            "usage": usage,
            "message_count": msg_count,
            "references": references,
        }

        # 后处理
        result = await worker.post_process_result(result, content)

        return {
            "final_answer": result.get("answer") or content,
            "suggestions": result.get("suggestions", []),
            "iterations": iteration,
            "completed": True,
            "message_count": msg_count,
        }

    async def _force_answer_node(state: AgentState) -> dict:
        """强制收尾节点（替代 AgentLoop 中 max_iterations 耗尽时的处理）"""
        messages = list(state.get("messages", []))
        usage = dict(state.get("usage", {}))

        # 添加强制总结提示
        force_prompt = PromptLoader.render(
            "lgraph/parallel_result.j2" if parallel_analysis else "lgraph/force_answer.j2",
            education=state.get("subtask_type") == "education",
            compact=getattr(worker, "education_mode", None),
            one_sentence="一句话" in (state.get("question") or ""),
            has_sources=bool(state.get("references")),
        )
        messages.append({"role": "user", "content": force_prompt})

        # 最后一轮已经禁用了工具，正文不再需要等待工具选择结果。
        # 只有单 Agent 路径安装了正文回调，Swarm 子任务仍只进入汇总。
        answer_iteration = state.get("iteration", 0) + 1
        started_at = time.monotonic()
        emitted = False

        def emit_body(token: str) -> None:
            nonlocal emitted
            if on_content_token and token:
                emitted = True
                on_content_token(token)

        try:
            openai_messages = convert_to_openai_messages(messages)
            if on_content_token or on_thinking:
                if on_progress:
                    on_progress("compose")
                response = await worker.llm_client.chat_with_tools_stream(
                    messages=openai_messages,
                    tools=None,
                    temperature=0.2 if parallel_analysis else 0.7,
                    on_content_token=emit_body if on_content_token else None,
                    on_reasoning_token=(
                        (lambda token: on_thinking(content=token, iteration=answer_iteration))
                        if on_thinking else None
                    ),
                )
            else:
                response = await worker.llm_client.chat_with_tools_retry(
                    messages=openai_messages,
                    tools=None,
                    temperature=0.2 if parallel_analysis else 0.7,
                )

            for name, value in (response.usage or {}).items():
                usage[name] = usage.get(name, 0) + value
            if parallel_analysis and (
                response.finish_reason != "stop" or response.malformed_tool_text
                or response.tool_calls or not (response.content or "").strip()
            ):
                return {"completed": True, "error": "incomplete", "usage": usage}
            final_answer = response.content or "抱歉，未能完成任务。"
        except Exception as e:
            logger.error("强制收尾 LLM 调用失败 ({})", type(e).__name__)
            if parallel_analysis:
                return {"completed": True, "error": "failed", "usage": usage}
            if emitted:
                # 已下发部分回答时不能重放或将半截回答当成功保存。
                raise
            final_answer = "抱歉，系统在处理您的问题时遇到了问题。建议您简化问题或稍后重试。"
        finally:
            if on_thinking_done:
                on_thinking_done(
                    iteration=answer_iteration,
                    elapsed_seconds=round(time.monotonic() - started_at, 2),
                )

        # 记录到短期记忆
        if (worker.short_term_memory
                and state.get("session_id")):
            effective_id = state.get("sub_session_id") or state.get("session_id")
            await worker.short_term_memory.add_message(
                session_id=effective_id,
                role="assistant",
                content=final_answer,
            )

        msg_count = state.get("message_count", 0) + 1
        references = state.get("references", [])
        iteration = state.get("iteration", 0)

        result = {
            "answer": final_answer,
            "iterations": iteration,
            "agent_id": state.get("agent_id", ""),
            "usage": usage,
            "message_count": msg_count,
            "references": references,
            "warning": "max_iterations_reached" if iteration >= max_iterations else "max_tool_calls_reached",
        }

        # 后处理
        result = await worker.post_process_result(result, final_answer)

        return {
            "final_answer": result.get("answer") or final_answer,
            "usage": usage,
            "iterations": iteration,
            "suggestions": result.get("suggestions", []),
            "completed": True,
            "messages": [messages[-1], {"role": "assistant", "content": final_answer}],
            "message_count": msg_count,
        }

    # ===== 条件路由函数 =====

    def _route_after_llm(state: AgentState) -> str:
        """LLM 调用后的路由决策（替代 AgentLoop 的 while 循环分支）"""
        if state.get("force_answer"):
            return "force_answer"

        if state.get("completed"):
            # LLM 调用异常：兜底文案已写入 final_answer，不能进 finalize_answer
            # （该节点会用 messages[-1] 覆盖，此时尾部是工具结果）
            return "error_exit" if state.get("error") else "done"

        messages = state.get("messages", [])
        if not messages:
            return "done"

        # 所有 tool_call_id 都必须配对。额度用完时由执行节点返回未执行说明。
        return "tool_execution" if _extract_tool_calls(messages[-1]) else "done"

    def _route_after_tool(state: AgentState) -> str:
        """工具执行后的路由决策"""
        if state.get("completed"):
            return "done"

        # 检查是否达到最大工具调用次数
        tool_call_count = state.get("tool_call_count", 0)
        iteration = state.get("iteration", 0)
        if tool_call_count >= max_tool_calls or iteration >= max_iterations:
            return "force_answer"

        # 回到 LLM 调用继续循环
        return "llm_call"

    # ===== 构建图 =====

    builder = StateGraph(AgentState)

    # 注册节点
    builder.add_node("prepare_messages", _prepare_messages)
    builder.add_node("llm_call", _llm_call)
    builder.add_node("tool_execution", _tool_execution_node)
    builder.add_node("force_answer", _force_answer_node)
    builder.add_node("finalize_answer", _finalize_answer_node)

    # 边连接
    builder.add_edge(START, "prepare_messages")
    builder.add_edge("prepare_messages", "llm_call")

    # llm_call 后的条件路由
    builder.add_conditional_edges(
        "llm_call",
        _route_after_llm,
        {
            "tool_execution": "tool_execution",
            "force_answer": "force_answer",
            "done": "finalize_answer",
            "error_exit": END,
        }
    )

    # 工具执行后的条件路由
    builder.add_conditional_edges(
        "tool_execution",
        _route_after_tool,
        {
            "llm_call": "llm_call",
            "force_answer": "force_answer",
            "done": "finalize_answer",
        }
    )

    # 正常结束 → END
    builder.add_edge("finalize_answer", END)

    # 强制收尾后结束
    builder.add_edge("force_answer", END)

    # 编译（子图无 interrupt，无需 checkpointer —— 按需引入 checkpoint）
    return builder.compile()


# ===== 辅助函数 =====

def _extract_assistant_content(message: Any) -> Optional[str]:
    """提取 assistant 消息正文；消息不是 assistant 角色时返回 None

    工具结果（ToolMessage / role=tool）不是模型正文，不能当最终回答使用。
    """
    if hasattr(message, 'type') and not isinstance(message, dict):
        if message.type != "ai":
            return None
        return getattr(message, 'content', "") or ""
    if isinstance(message, dict):
        if message.get("role") != "assistant":
            return None
        return message.get("content", "") or ""
    return None


def _format_answers(questions_ref: List[Dict], answers: Dict[str, Any]) -> str:
    """将用户回答格式化为 LLM 可读文本"""
    if not questions_ref or not answers:
        return json.dumps(answers, ensure_ascii=False) if answers else "（无回答）"

    lines = []
    for q in questions_ref:
        q_id = q.get("id", "")
        q_text = q.get("text", q.get("header", q_id))
        answer = answers.get(q_id, "")
        if isinstance(answer, list):
            answer_str = ", ".join(str(a) for a in answer)
        else:
            answer_str = str(answer) if answer else "（未回答）"
        lines.append(f"- {q_text}: {answer_str}")

    return "\n".join(lines)
