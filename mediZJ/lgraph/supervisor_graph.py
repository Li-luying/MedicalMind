"""
SupervisorGraph — 替代 SwarmCoordinator.process() 的 LangGraph 主图

将 process() 流水线映射为 LangGraph 状态图：
- retrieve_memories → clarify → assess_decompose → route
  - single → single_agent → finalize → END
  - swarm → send_workers (Send fan-out) → worker_executor → synthesize_results → finalize → END
  - fallback → single_agent → finalize → END

采用 Map-Reduce 模式：Send API 并行扇出 Worker，synthesize_results 汇总。
"""
import asyncio
from copy import copy
import math
import os
import time
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional, Callable
from loguru import logger

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt
from langgraph.checkpoint.memory import MemorySaver

from mediZJ.core.education_search import index_revision
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.knowledge.adaptive import add_source
from mediZJ.knowledge.evidence import plan_followup
from mediZJ.lgraph.supervisor_state import SupervisorState, WorkerInput
from mediZJ.lgraph.agent_subgraph import build_agent_subgraph
from mediZJ.lgraph.tool_registry import ToolRegistry, prefetch_education
from mediZJ.swarm.turn_policy import (
    QUICK_TOPICS,
    clear_followup,
    recent_urgent_history,
    review_reason,
    urgent_answers,
    urgent_input,
)
from mediZJ.swarm.citations import normalize_citations
from mediZJ.swarm.answer_review import review_answer, screen_evidence
from mediZJ.lgraph.decompose_rules import (
    confirmed_consultation, first_turn_education, general_lifestyle_request, public_evidence_question,
    required_parallel_tasks, try_rule_decompose,
)
from mediZJ.lgraph.evidence_tasks import evidence_tasks, symptom_tasks
from mediZJ.lgraph.symptom_intake import confirmed_symptoms, grounded_draft, intake_topic, questionnaire
from mediZJ.swarm.events import Event, EventType
from mediZJ.swarm.intent_classifier import IntentClassifier, is_plain_chat, try_rule_classify
from mediZJ.swarm.lead_agent import _QUESTION_TOOL_SCHEMA

# Trace
try:
    from mediZJ.trace.context import traced_span
    from mediZJ.trace.models import SpanType
    TRACE_AVAILABLE = True
except ImportError:
    TRACE_AVAILABLE = False


_LOOKUP_TIMEOUT = 8.0
_EVIDENCE_SYNTHESIS_TIMEOUT = 12.0
_WEB_WORKER_TIMEOUT = 30.0
_WEB_SYNTHESIS_TIMEOUT = 25.0


def _memory_budget_seconds() -> float:
    """只限制交互时对可选的相似案例的等待，零表示本轮不检索。"""
    try:
        value = float(os.getenv("MEM0_CHAT_TIMEOUT_SECONDS", "1.5"))
    except ValueError:
        return 1.5
    return max(0.0, value) if math.isfinite(value) else 1.5


async def retrieve_memories_with_intent_gate(
    coordinator,
    session_id: str,
    question: str,
    intent: str = "medical",
    *,
    state: Optional[SupervisorState] = None,
    allow_intake: bool = False,
) -> Dict[str, Any]:
    """先确认本轮历史。仅在需要澄清或分解时等待相似案例，保留个人档案。"""
    recent_history = await coordinator.short_term_memory.get_recent_messages(
        session_id=session_id, limit=None,
    )
    # 仅澄清与分解使用 similar_memories，直达咨询时不等待无消费者的远程检索。
    skip = intent == "others"
    topic = ""
    if state is not None:
        # 唯一历史若只是一次独立寒暄，首个白名单科普问题仍可直接检索。
        # 只精简此次模型上下文，不改用户会话或手动推理档位。
        if (len(recent_history) == 2 and all(isinstance(m, dict) for m in recent_history)
                and recent_history[0].get("role") == "user" and recent_history[1].get("role") == "assistant"
                and not any(m.get("images") for m in recent_history)
                and is_plain_chat(recent_history[0].get("content") or "")
                and first_turn_education({**state, "recent_history": []}) in QUICK_TOPICS):
            recent_history = []
        current = {**state, "recent_history": recent_history}
        active_emergency = urgent_input(question) or recent_urgent_history(current)
        if allow_intake and not active_emergency:
            topic = intake_topic(current)
        skip = skip or bool(topic) or active_emergency or bool(first_turn_education(current)) or _semantic_education(current) or (
            _clear_followup(current) and try_rule_decompose(current) is not None
        )
    similar_memories: List[Dict[str, Any]] = []
    budget = _memory_budget_seconds()
    skip = skip or budget == 0
    if not skip:
        try:
            similar_memories = await coordinator.long_term_memory.search_similar_sessions(
                query=question, limit=3, timeout_seconds=budget,
            )
        except Exception as exc:
            logger.warning("长期记忆检索失败 ({})", type(exc).__name__)

    return {
        "recent_history": recent_history,
        "similar_memories": similar_memories,
        "skip_long_term_retrieval": skip,
        "intake_topic": topic,
    }


def _semantic_education(state: Dict[str, Any]) -> bool:
    # 模型信号不能自行授权快速档、跳过知识核对或把自由文本放入公共缓存。
    return bool(state.get("general_education") and not review_reason(state)
                and confirmed_consultation(state, "单项科普"))


def _clear_followup(state: Dict[str, Any]) -> bool:
    """同一判定用于澄清与检索，避免因提前跳过检索而丢失后续需要的上下文。"""
    return clear_followup(state)


async def classify_intent(
    coordinator, question: str, session_id: str = "",
    on_content: Optional[Callable[[str], None]] = None,
    on_analyzing: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """明确意图按规则处理，开放问题在模型判断为非医疗时直接回答。"""
    classifier = getattr(coordinator, "intent_classifier", None) or IntentClassifier()
    if isinstance(classifier, IntentClassifier) and session_id and not try_rule_classify(question):
        try:
            history = await coordinator.short_term_memory.get_recent_messages(session_id=session_id, limit=8)
        except Exception as exc:
            logger.warning("分流时读取当前对话失败 ({})", type(exc).__name__)
            history = []
        result = await classifier.classify_or_answer(question, history, on_content, on_analyzing)
    else:
        result = await classifier.classify(question)
    return {
        "intent": result.intent,
        "intent_confidence": result.confidence,
        "intent_source": result.source,
        "intent_reason": result.reason,
        "skip_long_term_retrieval": result.skip_long_term,
        # others 意图：直接聊天回应，跳过任务分解
        "chat_mode": result.skip_long_term,
        "chat_reply_text": result.reply if result.skip_long_term else "",
        "general_education": getattr(result, "general_education", False) is True,
    }


def route_by_intent(state: Dict[str, Any]) -> str:
    """根据意图路由：others（寒暄/无关话题）→ 非医疗直答；medical → 先检索记忆再澄清。"""
    if state.get("chat_mode") or state.get("intent") == "others":
        return "chat_reply"
    return "retrieve_memories"


def build_supervisor_graph(
    coordinator,                    # SwarmCoordinator 实例（持有所有 Agent、记忆管理器等）
    tool_registry: ToolRegistry,    # 共享的 ToolRegistry
    event_callback: Optional[Callable] = None,
    hitl_enabled: bool = False,
) -> CompiledStateGraph:
    """
    构建主 SupervisorGraph

    Args:
        coordinator: SwarmCoordinator 实例
        tool_registry: 工具注册中心
        event_callback: 事件回调（用于流式 SSE 推送）
        hitl_enabled: 是否启用 HITL 问卷（流式路径 True）。True 时挂载 checkpointer
                      以支持 _clarify 节点内的动态 interrupt()；False 时图无 interrupt、
                      不挂载 checkpointer（按需引入 checkpoint）。

    Returns:
        编译后的 CompiledStateGraph
    """
    lead_agent = coordinator.lead_agent
    # 临时医疗会话由服务端先行分流。空元组也代表完全隔离的第一轮。
    temporary_history = getattr(coordinator, "temporary_history", None)
    temporary = isinstance(temporary_history, tuple)

    review_enabled = getattr(coordinator, "review_answers", False) is True and not temporary
    adaptive = tool_registry.adaptive if isinstance(tool_registry, ToolRegistry) and not temporary else None
    initial_revision = index_revision()
    short_budget = review_enabled and getattr(coordinator.llm_client, "reasoning_effort", None) in ("low", "none")
    answer_style = getattr(coordinator, "answer_style", "auto")
    answer_instructions = getattr(coordinator, "answer_instructions", "")

    def compact_allowed(instructions: str) -> bool:
        # 按需和简洁不增加推理步骤。附加的渠道要求或详细模式仍须走完整提示。
        return answer_style in ("auto", "concise") and (not instructions or instructions == answer_instructions)

    async def finalize_body(state, answer, refs, usage, reason, agent_id, *, excerpts=False, merge_notes=False):
        # 先复核，再产生可见正文、摘要与历史。用户不会先收到高风险草稿。
        if not review_enabled:
            return normalize_citations(answer, refs), True
        if reason and event_callback:
            event_callback(Event(
                type=EventType.THINKING_PROGRESS, source_agent=agent_id, data={"stage": "verify"},
            ))
        checked, keep_followups = await review_answer(
            coordinator.llm_client, state, reason, answer, refs, usage,
            allow_excerpts=excerpts, merge_notes=merge_notes, answer_style=answer_style,
        )
        if reason and event_callback:
            event_callback(Event(
                type=EventType.AGENT_CONTENT_DELTA, source_agent=agent_id,
                data={"token": checked, "is_final": True},
            ))
        return checked, keep_followups

    def _get_worker_by_id(agent_id: str):
        return coordinator.get_worker(agent_id)

    def _is_evidence_plan(state: SupervisorState) -> bool:
        return bool(
            review_enabled and state.get("evidence_plan") is True
            and public_evidence_question(state) and state.get("subtasks") == evidence_tasks()
        )

    def _is_symptom_plan(state: SupervisorState) -> bool:
        return bool(
            review_enabled and hitl_enabled and confirmed_symptoms(state)
            and state.get("subtasks") == symptom_tasks()
        )

    # ===== 节点函数 =====

    async def _intent_classify(state: SupervisorState) -> dict:
        """节点: 独立意图分类（others → 非医疗直答；medical → 澄清流程）"""
        announced = False

        def emit_analysis() -> None:
            if event_callback:
                event_callback(Event(
                    type=EventType.THINKING_PROGRESS, source_agent="intent_classifier",
                    data={"stage": "analyze"},
                ))

        def emit_general(token: str) -> None:
            nonlocal announced
            if not event_callback:
                return
            if not announced:
                announced = True
                event_callback(Event(
                    type=EventType.INTENT_CLASSIFIED, source_agent="intent_classifier",
                    data={"intent": "others", "confidence": 1.0, "source": "llm",
                          "reason": "直接回答非医疗问题", "skip_long_term_retrieval": True},
                ))
            event_callback(Event(
                type=EventType.AGENT_CONTENT_DELTA,
                source_agent="lead_agent",
                data={"token": token, "is_final": True},
            ))

        context = state.get("context") or {}
        if temporary:
            rule = try_rule_classify(state["question"])
            result = {
                "intent": "medical", "intent_source": "rule" if rule and not rule.skip_long_term else "context",
                "intent_confidence": 0.9, "intent_reason": "临时问诊",
                "skip_long_term_retrieval": True, "chat_mode": False,
            }
        elif state.get("task_id") or context.get("has_images") or state.get("safety_flags") or urgent_input(state["question"]):
            # 带入的任务/图片优先于“你好”等简短的附言。
            result = {
                "intent": "medical", "intent_source": "context", "intent_confidence": 0.9,
                "intent_reason": "存在医疗任务或附件", "skip_long_term_retrieval": False, "chat_mode": False,
            }
        else:
            result = await classify_intent(
                coordinator, state["question"], state["session_id"],
                on_content=emit_general if event_callback else None, on_analyzing=emit_analysis,
            )

        if event_callback and not announced:
            event_callback(Event(
                type=EventType.INTENT_CLASSIFIED,
                source_agent="intent_classifier",
                data={
                    "intent": result["intent"],
                    "confidence": result["intent_confidence"],
                    "source": result["intent_source"],
                    "reason": result.get("intent_reason", ""),
                    "skip_long_term_retrieval": result["skip_long_term_retrieval"],
                },
            ))

        logger.info(f"[SupervisorGraph] 意图识别: {result['intent']} ({result['intent_source']})")
        return result

    async def _retrieve_memories(state: SupervisorState) -> dict:
        """节点: 检索短期记忆 + 长期记忆（位于 clarify 之前，供澄清判断参考）"""
        if adaptive:
            adaptive.question = state["question"]
        prepare = getattr(coordinator, "prepare_medical", None)
        if prepare:
            prepare()
        if temporary:
            return {
                "recent_history": list(temporary_history or ()), "similar_memories": [],
                "skip_long_term_retrieval": True, "personal_profile": "",
            }
        personal_text = coordinator.personal_profile.to_text()
        profile = personal_text if personal_text != "暂无" else ""
        allow_intake = bool(
            review_enabled and hitl_enabled and coordinator.questionnaire_manager
            and not profile and not (state.get("context") or {}).get("verified_experiences")
        )
        try:
            result = await retrieve_memories_with_intent_gate(
                coordinator=coordinator,
                session_id=state["session_id"],
                question=state["question"],
                intent=state.get("intent", "medical"),
                state=state,
                allow_intake=allow_intake,
            )
        except Exception as exc:
            logger.warning(f"记忆检索失败，使用空记忆继续: {exc}")
            result = {"recent_history": [], "similar_memories": []}
        else:
            current = {**state, **result}
            if first_turn_education(current):
                await prefetch_education(tool_registry, current, _get_worker_by_id("consultation_agent"))

        context = state.get("context") or {}
        read_experiences = getattr(coordinator, "experience_reader", None)
        if read_experiences:
            context = {**context, **await asyncio.to_thread(read_experiences)}
            result["context"] = context

        # 刷新 Worker 档案（含已验证的应答策略）
        verified = context.get("verified_experiences", "")
        coordinator._refresh_worker_profiles(verified)

        result["personal_profile"] = profile
        if verified:
            # 延迟读取的应答策略仍须交给常规澄清结合背景判断。
            result["intake_topic"] = ""

        logger.info(
            f"[SupervisorGraph] 记忆检索完成: "
            f"recent={len(result['recent_history'])}条, "
            f"similar={len(result['similar_memories'])}条"
        )

        return result

    # clarify 最大轮数（LLM 自决 + 硬上限）
    _CLARIFY_MAX_ROUNDS = 3

    def _ask_questionnaire(data: dict, iteration: int) -> dict:
        """本地与模型问卷共用事件、唯一 ID 和同一个可恢复的挂起点。"""
        questionnaire_id = str(uuid.uuid4())
        questions = data["questions"]
        payload = {"questionnaire_id": questionnaire_id, "questionnaire_data": data}
        if event_callback:
            event_callback(Event(
                type=EventType.AGENT_TOOL_STEP, source_agent=lead_agent.agent_id,
                data={
                    "tool_name": "question_for_user",
                    "arguments": {"round": iteration, "question_count": len(questions),
                                  "question_titles": [q["header"] for q in questions]},
                    "result": "等待用户回答", "success": True, "iteration": iteration,
                    "phase": "clarify", "status": "waiting",
                },
            ))
            event_callback(Event(
                type=EventType.AGENT_QUESTIONNAIRE, source_agent=lead_agent.agent_id, data=payload,
            ))
        return {
            "clarify_pending": {**payload, "type": "questionnaire", "source_agent": lead_agent.agent_id},
            "clarify_complete": False,
        }

    async def _clarify_decide(state: SupervisorState) -> dict:
        """节点: 澄清决策——LLM 判断是否需要（继续）发问卷

        每轮用已收集答案（clarify_answers）喂回 LLM；判定需澄清则生成
        新问卷 payload 存 clarify_pending 并 goto clarify_ask 挂起。
        达到硬上限 _CLARIFY_MAX_ROUNDS 时不再调用 LLM，直接汇总完成。

        非流式模式（hitl_enabled=False）无 checkpointer，直接跳过澄清。
        """
        if not coordinator.questionnaire_manager:
            logger.debug("QuestionnaireManager 未配置，跳过澄清阶段")
            return {"clarify_complete": True, "collected_info": ""}

        if not hitl_enabled:
            logger.debug("非流式模式（无 HITL），跳过澄清阶段")
            return {"clarify_complete": True, "collected_info": ""}

        current_round = state.get("clarify_round", 0)
        iteration = current_round + 1

        def _emit_clarify_thinking(content: str, status: str = "running") -> None:
            if event_callback:
                event_callback(Event(
                    type=EventType.AGENT_THINKING,
                    source_agent=lead_agent.agent_id,
                    data={
                        "content": content,
                        "iteration": iteration,
                        "phase": "clarify",
                        "title": f"信息澄清（第 {iteration} 轮）",
                        "status": status,
                    },
                ))

        def _emit_clarify_done(status: str = "completed") -> None:
            if event_callback:
                event_callback(Event(
                    type=EventType.AGENT_THINKING_DONE,
                    source_agent=lead_agent.agent_id,
                    data={
                        "iteration": iteration,
                        "phase": "clarify",
                        "status": status,
                        "elapsed_seconds": round(time.monotonic() - think_start, 1),
                    },
                ))

        if not temporary and (
            urgent_input(state["question"])
            or urgent_answers(state.get("clarify_answers"))
            or recent_urgent_history(state)
        ):
            # 初始告警或答卷新增危险信号已实时显示，不再让用户等待下一份问卷。
            return {"clarify_complete": True, "collected_info": _merge_clarify_info(
                state.get("clarify_rounds", [])
            )}

        topic = state.get("intake_topic")
        if review_enabled and topic:
            think_start = time.monotonic()
            if current_round == 0:
                pending = _ask_questionnaire(questionnaire(topic), iteration)
                _emit_clarify_done("waiting")
                return pending
            if confirmed_symptoms(state):
                _emit_clarify_done()
                return {"clarify_complete": True, "collected_info": _merge_clarify_info(state["clarify_rounds"])}

        # 硬上限：先查再调 LLM，保证第 MAX_ROUNDS+1 次 LLM 不会被调用
        if current_round >= _CLARIFY_MAX_ROUNDS:
            logger.info(f"[SupervisorGraph] clarify 达到最大轮数 {_CLARIFY_MAX_ROUNDS}，结束澄清")
            think_start = time.monotonic()
            _emit_clarify_thinking("已达到信息澄清轮数上限，将使用已收集信息继续分析。", "skipped")
            _emit_clarify_done("skipped")
            return {
                "clarify_complete": True,
                "collected_info": _merge_clarify_info(
                    state.get("clarify_rounds", [])
                ),
            }

        if first_turn_education(state) or _semantic_education(dict(state)):
            think_start = time.monotonic()
            _emit_clarify_thinking("独立健康科普问题，无需填写问卷。", "skipped")
            _emit_clarify_done("skipped")
            return {"clarify_complete": True, "collected_info": "",
                    "direct_consultation": _semantic_education(dict(state))}

        if _clear_followup(dict(state)):
            logger.info("[SupervisorGraph] clarify 短路：追问轮且意图明确，跳过 LLM 判定")
            think_start = time.monotonic()
            _emit_clarify_thinking("已有上一轮对话信息，无需追问，直接进入分析。", "skipped")
            _emit_clarify_done("skipped")
            return {"clarify_complete": True, "collected_info": ""}

        # 构建上下文（含已收集答案，供 LLM 判断是否还需追问）
        from mediZJ.core.prompt_loader import PromptLoader as _PL
        from mediZJ.core.tools.questionnaire import (
            parse_questionnaire,
            _build_questionnaire_data,
        )

        context_text = _build_clarify_context(state)
        # 用"问题文本: 答案"可读格式回传已收集信息（避免 q0/q1 内部 key 无法关联问题）
        collected_text = _format_collected_answers(state.get("clarify_rounds", []))
        if collected_text:
            context_text += f"\n\n## 已收集信息\n{collected_text}"

        plan_candidate = review_enabled and public_evidence_question(state)
        if plan_candidate:
            messages = [
                {"role": "system", "content": _PL.load("swarm/evidence_plan.j2")},
                {"role": "user", "content": state["question"]},
            ]
        else:
            messages = [
                {"role": "system", "content": lead_agent._get_clarify_system_prompt()},
                {"role": "user", "content": _PL.render(
                    "swarm/lead_clarify_user.j2",
                    question=state["question"],
                    context=context_text,
                )},
            ]
        think_start = time.monotonic()
        _emit_clarify_thinking("正在判断当前信息是否足以支持后续医疗分析。")
        try:
            if event_callback:
                response = await lead_agent.llm_client.chat_with_tools_stream(
                    messages=messages,
                    tools=[_QUESTION_TOOL_SCHEMA],
                    tool_choice="auto",
                    temperature=0 if plan_candidate else 0.3,
                    on_reasoning_token=lambda token: _emit_clarify_thinking(token),
                )
            else:
                response = await lead_agent.llm_client.chat_with_tools(
                    messages=messages,
                    tools=[_QUESTION_TOOL_SCHEMA],
                    tool_choice="auto",
                    temperature=0 if plan_candidate else 0.3,
                )
        except Exception as e:
            logger.error(f"LeadAgent clarify LLM error: {e}")
            _emit_clarify_thinking("信息澄清判断失败，结束澄清并继续后续分析。", "failed")
            _emit_clarify_done("failed")
            return {"clarify_complete": True, "collected_info": collected_text}

        if not response.has_tool_calls():
            logger.info("[SupervisorGraph] clarify: 无需额外信息，结束澄清")
            _emit_clarify_thinking("当前信息已足够，无需继续追问。", "completed")
            _emit_clarify_done()
            return {
                "clarify_complete": True,
                "direct_consultation": confirmed_consultation(state, response.content),
                "evidence_plan": (
                    plan_candidate and response.finish_reason == "stop"
                    and not response.malformed_tool_text
                    and (response.content or "").strip() == "指南与实践"
                ),
                "collected_info": _merge_clarify_info(
                    state.get("clarify_rounds", [])
                ),
            }

        tool_call = response.tool_calls[0]
        if tool_call.name != "question_for_user":
            logger.warning(f"LeadAgent clarify: 未预期的工具调用 {tool_call.name}")
            _emit_clarify_thinking("模型返回了非预期工具，已结束澄清。", "failed")
            _emit_clarify_done("failed")
            return {
                "clarify_complete": True,
                "collected_info": _merge_clarify_info(
                    state.get("clarify_rounds", [])
                ),
            }

        questionnaire_xml = tool_call.arguments.get("questionnaire", "")
        try:
            questions = parse_questionnaire(questionnaire_xml)
        except Exception as e:
            logger.error(f"LeadAgent clarify: 问卷解析失败: {e}")
            _emit_clarify_thinking("问卷内容解析失败，已结束澄清。", "failed")
            _emit_clarify_done("failed")
            return {
                "clarify_complete": True,
                "collected_info": _merge_clarify_info(
                    state.get("clarify_rounds", [])
                ),
            }

        pending = _ask_questionnaire(_build_questionnaire_data(questions), iteration)
        _emit_clarify_thinking(f"需要补充 {len(questions)} 项信息，已发起问卷。", "waiting")
        _emit_clarify_done("waiting")
        return pending

    async def _clarify_ask(state: SupervisorState) -> dict:
        """节点: 澄清挂起点——唯一的 interrupt()；resume 返回用户 answers

        resume 时该节点重跑（无 LLM/无事件发射），interrupt() 直接返回本轮答案。
        """
        pending = state.get("clarify_pending", {})
        if not pending:
            logger.warning("clarify_ask 被调用但无 pending 问卷，直接结束")
            return {"clarify_complete": True, "collected_info": ""}

        user_answer = interrupt(pending)

        answers = user_answer or {}
        current_round = state.get("clarify_round", 0)
        round_no = current_round + 1

        # 日志用问题文本格式化（避免展示 q0/q1 内部 key）
        from mediZJ.core.tools.questionnaire import format_answers_for_llm
        questions_ref = pending["questionnaire_data"]["questions"]
        readable = format_answers_for_llm(questions_ref, answers) or "（空回答）"
        logger.info("[SupervisorGraph] 收到第 {} 轮问卷回答", round_no)

        if event_callback:
            event_callback(Event(
                type=EventType.AGENT_TOOL_STEP,
                source_agent=lead_agent.agent_id,
                data={
                    "tool_name": "question_for_user",
                    "arguments": {"round": round_no},
                    "result": readable,
                    "success": True,
                    "iteration": round_no,
                    "phase": "clarify",
                    "status": "completed",
                },
            ))

        # 累积答案：本轮 answers 合并进 clarify_answers；记录到 clarify_rounds
        merged = dict(state.get("clarify_answers", {}))
        merged.update(answers)

        return {
            "clarify_round": round_no,
            "clarify_answers": merged,
            # SupervisorState 的 operator.add 已经保留旧轮次，只返回增量。
            "clarify_rounds": [{
                "round": round_no,
                "payload": pending,
                "answers": answers,
            }],
            "clarify_pending": None,
        }

    async def _assess_decompose(state: SupervisorState) -> dict:
        """节点: 任务分解（替代 coordinator._do_assess_decompose）"""
        if review_enabled and state.get("evidence_plan") is True and public_evidence_question(state):
            return {"subtasks": evidence_tasks()}
        if review_enabled:
            required = required_parallel_tasks(state)
            if required:
                return {"subtasks": required}
            if hitl_enabled and confirmed_symptoms(state):
                return {"subtasks": symptom_tasks()}
        # 独立科普、单点追问直接交给咨询 Worker。
        # 有历史不代表在延续旧问题。换题、补充症状及用药风险重新判断分工。
        rule_subtasks = (
            try_rule_decompose(state)
            if temporary or not state.get("recent_history") or clear_followup(state, after_clarification=True) else None
        )
        if rule_subtasks is not None:
            logger.info("[SupervisorGraph] 任务分解规则短路: 1 个 consultation 子任务")
            if event_callback:
                event_callback(Event(
                    type=EventType.AGENT_THINKING,
                    source_agent="lead_agent",
                    data={
                        "content": "单一健康咨询，直接由健康咨询 Agent 作答。",
                        "topic": "advice" if state.get("direct_consultation") else first_turn_education(state),
                        "iteration": 1,
                        "phase": "decompose",
                        "title": "任务分解",
                        "status": "skipped",
                    },
                ))
                event_callback(Event(
                    type=EventType.AGENT_THINKING_DONE,
                    source_agent="lead_agent",
                    data={"iteration": 1, "elapsed_seconds": 0.0,
                          "phase": "decompose", "status": "skipped"},
                ))
            return {"subtasks": rule_subtasks}

        # 注入 LeadAgent thinking 回调
        if event_callback:
            def _on_think(content, iteration):
                event_callback(Event(
                    type=EventType.AGENT_THINKING,
                    source_agent="lead_agent",
                    data={
                        "content": content,
                        "iteration": iteration,
                        "phase": "decompose",
                        "title": "任务分解",
                        "status": "running",
                    },
                ))

            def _on_think_done(iteration, elapsed_seconds):
                event_callback(Event(
                    type=EventType.AGENT_THINKING_DONE,
                    source_agent="lead_agent",
                    data={"iteration": iteration, "elapsed_seconds": elapsed_seconds,
                          "phase": "decompose", "status": "completed"},
                ))

            lead_agent.set_on_thinking(_on_think)
            lead_agent.set_on_thinking_done(_on_think_done)

        enhanced_context = {
            "personal_profile": state.get("personal_profile", ""),
            "recent_history": state.get("recent_history", []),
            "historical_cases": state.get("similar_memories", []),
            "collected_info": state.get("collected_info", ""),
            "verified_experiences": state.get("context", {}).get(
                "verified_experiences", ""
            ),
        }

        _ctx = traced_span(SpanType.STAGE, name="assess_decompose") if TRACE_AVAILABLE else None
        if _ctx:
            _ctx.__enter__()

        try:
            assessment = await lead_agent.assess_and_decompose(
                question=state["question"],
                context=enhanced_context,
            )
        finally:
            if _ctx:
                _ctx.__exit__(None, None, None)
            lead_agent.set_on_thinking(None)
            lead_agent.set_on_thinking_done(None)

        subtasks = assessment.get("subtasks", [])
        logger.info(f"[SupervisorGraph] 任务分解完成: {len(subtasks)} 个子任务")

        return {
            "subtasks": subtasks,
        }

    async def _single_agent_node(state: SupervisorState) -> dict:
        """节点: 单 Agent 或 Fallback 模式执行（替代 coordinator._execute_branch_with_agent）

        包含 AgentSubGraph 的完整执行 + SessionSummary 保存 + citations 格式化。
        """
        subtasks = state.get("subtasks", [])
        if not subtasks:
            # Fallback
            task = {"type": "general", "description": state["question"],
                    "assigned_agent": "consultation_agent", "id": "fallback"}
        else:
            task = subtasks[0]

        agent_id = task.get("assigned_agent", "consultation_agent")
        worker = _get_worker_by_id(agent_id)
        if worker is None:
            worker = _get_worker_by_id("consultation_agent")
            agent_id = "consultation_agent"
        # 并行子任务可以使用同一类 Worker，回调只属于各自的调用。
        worker = copy(worker)
        if review_enabled:
            # 此处已注入主会话上下文，子任务的中间草稿无需写入短期记忆。
            worker.short_term_memory = None
        reason = review_reason(state) if review_enabled else ""
        if review_enabled and agent_id == "diagnostic_agent" and not reason:
            reason = "complex"
        # 只精简网页独立科普的提示，不改变工具权限、手选篇幅、个人资料或医疗复核。
        worker.education_mode = None
        # 已确认单项科普时，再核对原句和上下文后沿用标准工具节点。
        # 不让 Worker 重复决定工具，也不把这种开放问句送入公共缓存。
        worker.direct_knowledge = bool(
            review_enabled and not reason and state.get("direct_consultation")
            and agent_id == "consultation_agent" and task.get("id") == "rule"
            and not worker.user_context and not state.get("similar_memories")
            and confirmed_consultation(state, "单项科普")
        )
        if (
            review_enabled and agent_id == "consultation_agent"
            and task.get("id") == "rule" and task.get("type") == "education"
            and compact_allowed(worker.channel_instructions)
        ):
            topic = first_turn_education(state)
            if not reason and topic in QUICK_TOPICS:
                worker.education_mode = "brief"
            elif reason == "medication" and topic == "medication" and not worker.user_context:
                worker.education_mode = "medication"
        if adaptive:
            worker.channel_instructions += "\n\n" + PromptLoader.render("swarm/adaptive_worker.j2", parallel=False)

        sub_session_id = f"{state['session_id']}:{agent_id}:{task.get('id', 'single')}"

        # 注入流式回调
        if event_callback:
            _inject_worker_callbacks(
                worker,
                agent_id,
                event_callback,
                stream_final_content=not reason,
            )

        def report_step(stage: str) -> None:
            if event_callback:
                event_callback(Event(
                    type=EventType.THINKING_PROGRESS, source_agent=agent_id, data={"stage": stage},
                ))

        # Trace: AGENT span
        _ctx = traced_span(SpanType.AGENT, name=agent_id) if TRACE_AVAILABLE else None
        if _ctx:
            _ctx.__enter__()

        try:
            # 构建并执行 AgentSubGraph
            subgraph = build_agent_subgraph(
                worker=worker,
                tool_registry=tool_registry,
                max_iterations=worker.config.get('max_iterations', 10),
                max_tool_calls=1,
                on_thinking=worker.on_thinking,
                on_tool_step=worker.on_tool_step,
                on_thinking_done=worker.on_thinking_done,
                on_content_token=worker.on_content_token,
                on_progress=report_step if event_callback else None,
            )

            result = await subgraph.ainvoke({
                "agent_id": agent_id,
                "sub_session_id": sub_session_id,
                "session_id": state["session_id"],
                "subtask_id": task.get("id", ""),
                "subtask_type": task.get("type", ""),
                "subtask_description": task.get("description", ""),
                "question": state["question"],  # 含图片分析文本的完整问题
                "collected_info": state.get("collected_info", ""),
                "recent_history": state.get("recent_history", []),
                "max_iterations": worker.config.get('max_iterations', 10),
                "max_tool_calls": 1,
            })
        finally:
            if _ctx:
                _ctx.__exit__(None, None, None)
            if event_callback:
                _cleanup_worker_callbacks(worker)

        final_answer = result.get("final_answer", "")
        token_usage = result.get("usage", {})
        msg_count = result.get("message_count", 0)
        citations = result.get("references", [])

        # 剥离 followups 标记块（正文不得含标记，建议区单独使用）
        from mediZJ.swarm.swarm_coordinator import parse_followups
        final_answer, followups = parse_followups(final_answer)
        final_answer, keep_followups = await finalize_body(
            state, final_answer, citations, token_usage, reason, agent_id,
        )

        if not temporary:
            # 保存 SessionSummary
            coordinator._save_session_summary(
                session_id=state["session_id"],
                question=state["question"],
                agent_id=agent_id,
                final_answer=final_answer,
                start_time=datetime.fromisoformat(state["start_time"])
                    if state.get("start_time") else datetime.now(),
                usage=token_usage,
                message_count=msg_count,
            )

        # 只保留正文真正引用过的来源：模型没标注 [N] 就不挂参考资料
        from mediZJ.swarm.swarm_coordinator import filter_used_citations
        citations = filter_used_citations(final_answer, citations)

        # 程序化追加参考资料章节
        if citations:
            ref_section = coordinator.format_references_section(citations)
            if ref_section:
                reference_text = "\n" + ref_section
                final_answer += reference_text
                if event_callback:
                    event_callback(Event(
                        type=EventType.AGENT_CONTENT_DELTA,
                        source_agent=agent_id,
                        data={"token": reference_text, "is_final": True},
                    ))

        if not temporary:
            # 子会话合并到主会话
            await coordinator.short_term_memory.add_message(
                session_id=state["session_id"], role="user",
                content=state["question"],
            )
            memory = coordinator.short_term_memory
            if review_enabled or getattr(memory, "storage_type", None) == "redis":
                # 单 Agent 回答也走异步追加和压缩检查，避免同步 Redis 调用阻塞主图。
                await memory.add_message(state["session_id"], "assistant", final_answer)
                if not review_enabled:
                    await asyncio.to_thread(memory.clear_session, sub_session_id)
            else:
                memory.merge_sub_session(
                    main_session_id=state["session_id"],
                    sub_session_id=sub_session_id,
                    summary_text=final_answer,
                )

        return {
            "final_answer": final_answer,
            "citations": citations,
            "usage": token_usage,
            "agents_involved": [agent_id],
            "swarm_enabled": False,
            "mode": "single_agent" if len(subtasks) == 1 else "fallback",
            "route_reason": (
                f"单任务路由到 {agent_id}" if len(subtasks) == 1
                else "无可用子任务，降级到 ConsultationAgent"
            ),
            "suggestions": (
                followups or result.get("suggestions") or coordinator.extract_suggestions(final_answer)
            ) if keep_followups else [],
        }

    async def _chat_reply_node(state: SupervisorState) -> dict:
        """节点: 非医疗请求复用分流阶段的回答，纯问候由 LeadAgent 直接回应"""
        # 联合分流已推送非医疗正文，此处仅写入短期历史。明确的寒暄则
        # 只调用一次聊天模型，无需把以往的健康记录发给它。
        answer = state.get("chat_reply_text")
        if not answer:
            recent_history: List[Dict[str, Any]] = []
            if state.get("intent_source") != "rule":
                try:
                    recent_history = await coordinator.short_term_memory.get_recent_messages(
                        session_id=state["session_id"], limit=None,
                    )
                except Exception as exc:
                    logger.warning("闲聊短期记忆检索失败 ({})", type(exc).__name__)
            _ctx = traced_span(SpanType.STAGE, name="chat_reply") if TRACE_AVAILABLE else None
            if _ctx:
                _ctx.__enter__()
            try:
                reply = await lead_agent.chat_reply(
                    question=state["question"],
                    context={"recent_history": recent_history},
                    event_callback=event_callback,
                )
            finally:
                if _ctx:
                    _ctx.__exit__(None, None, None)

            answer = reply.get("answer", "")

        # 记录到短期记忆（chat 模式也需要，否则后续"我刚才问了什么"无法召回）
        await coordinator.short_term_memory.add_message(
            session_id=state["session_id"], role="user",
            content=state["question"],
        )
        await coordinator.short_term_memory.add_message(
            session_id=state["session_id"], role="assistant",
            content=answer,
        )

        logger.info("[SupervisorGraph] 非医疗回复完成")

        return {
            "final_answer": answer,
            "citations": [],
            "usage": {},
            "agents_involved": ["lead_agent"],
            "swarm_enabled": False,
            "mode": "chat",
            "route_reason": "非医疗请求，模型直接回答",
            "suggestions": [],
            "subtasks": [],
        }

    def _send_workers_node(state: SupervisorState) -> dict:
        """节点: Send 扇出准备——不实际执行，仅做状态传递准备

        实际的扇出由 _fan_out_to_workers 条件边完成。
        """
        subtasks = state.get("subtasks", [])
        logger.info(f"[SupervisorGraph] Swarm Map-Reduce: {len(subtasks)} Workers")

        # 模型可能省略或重复编号，状态、子会话和结果必须共用同一个编号。
        seen: set[str] = set()
        normalized = []
        for task in subtasks:
            task_id = str(task.get("id") or "")
            if not task_id or task_id in seen:
                task_id = str(uuid.uuid4())
            seen.add(task_id)
            agent_id = task.get("assigned_agent")
            if not isinstance(agent_id, str) or _get_worker_by_id(agent_id) is None:
                agent_id = "consultation_agent"
            normalized.append({**task, "id": task_id, "assigned_agent": agent_id})
        return {
            "subtasks": normalized,
            "swarm_contributions": {},
            "swarm_subtasks_status": {task_id: "pending" for task_id in seen},
            "swarm_enabled": True,
            "mode": "swarm",
            "swarm_events": [],
        }

    async def _worker_executor_node(state: WorkerInput) -> dict:
        """Send 目标节点: 每个 Worker 独立执行 AgentSubGraph（Map 阶段）"""
        agent_id = state.get("agent_id", "consultation_agent")
        worker = _get_worker_by_id(agent_id)
        if worker is None:
            worker = _get_worker_by_id("consultation_agent")
            agent_id = "consultation_agent"
        # 并行子任务可以使用同一类 Worker，回调只属于各自的调用。
        worker = copy(worker)
        if review_enabled:
            # 此处已注入主会话上下文，子任务的中间草稿无需写入短期记忆。
            worker.short_term_memory = None
            worker.evidence_only = state.get("evidence_only") is True
            worker.parallel_analysis = not worker.evidence_only
            # 展示偏好只约束最终答复，子任务仍按内部笔记格式返回材料。
            if worker.channel_instructions == answer_instructions:
                worker.channel_instructions = ""
            worker.config = {**worker.config, "temperature": 0.2}

        if adaptive:
            adaptive.parallel = True
            worker.channel_instructions += "\n\n" + PromptLoader.render("swarm/adaptive_worker.j2", parallel=True)
        subtask = state.get("subtask", {})
        sub_session_id = state.get("sub_session_id", "")

        # 注入流式回调
        if event_callback:
            _inject_worker_callbacks(worker, agent_id, event_callback)

            # 发射 AGENT_START
            event_callback(Event(
                type=EventType.SUBTASK_STARTED,
                source_agent=agent_id,
                data={"subtask_id": subtask.get("id", ""), "type": subtask.get("type", "")},
            ))

        # Trace: AGENT span
        _ctx = traced_span(SpanType.AGENT, name=agent_id) if TRACE_AVAILABLE else None
        if _ctx:
            _ctx.__enter__()

        timeout = _WEB_WORKER_TIMEOUT if short_budget else 90.0
        if review_enabled and worker.evidence_only:
            timeout = _LOOKUP_TIMEOUT
        try:
            subgraph = build_agent_subgraph(
                worker=worker,
                tool_registry=tool_registry,
                max_iterations=worker.config.get('max_iterations', 5),
                max_tool_calls=1,
                on_thinking=worker.on_thinking,
                on_tool_step=worker.on_tool_step,
                on_thinking_done=worker.on_thinking_done,
                on_content_token=worker.on_content_token,
            )

            result = await asyncio.wait_for(
                subgraph.ainvoke({
                    "agent_id": agent_id,
                    "sub_session_id": sub_session_id,
                    "session_id": state.get("session_id", ""),
                    "subtask_id": subtask.get("id", ""),
                    "subtask_type": subtask.get("type", ""),
                    "subtask_description": subtask.get("description", ""),
                    "question": state["question"],  # 含图片分析文本的完整问题
                    "collected_info": state.get("collected_info", ""),
                    "recent_history": state.get("recent_history", []),
                    "max_iterations": worker.config.get('max_iterations', 10),
                    "max_tool_calls": 1,
                }),
                timeout=timeout,
            )

            timeout_occurred = False
        except asyncio.TimeoutError:
            logger.warning(f"Worker {agent_id} 超时 ({timeout}s)")
            result = {
                "final_answer": f"[{agent_id}] 分析超时，未能完成。",
                "references": [],
                "usage": {},
                "message_count": 0,
                "iterations": 0,
                "agent_id": agent_id,
            }
            timeout_occurred = True
        finally:
            if _ctx:
                _ctx.__exit__(None, None, None)
            if event_callback:
                _cleanup_worker_callbacks(worker)

        status = "timeout" if timeout_occurred else "completed"
        if status == "completed" and result.get("error"):
            status = "failed"
        if review_enabled and status != "completed":
            # 失败、超时和半条回答都不能成为另一个分支的依据。
            result = {**result, "final_answer": "", "references": []}
        # 发射 AGENT_COMPLETE
        if event_callback:
            event_callback(Event(
                type=EventType.SUBTASK_COMPLETED,
                source_agent=agent_id,
                data={
                    "subtask_id": subtask.get("id", ""),
                    "status": status,
                    "answer_preview": "" if review_enabled else result.get("final_answer", "")[:200],
                },
            ))

        return {
            "swarm_contributions": {
                agent_id: [{
                    "agent_id": agent_id,
                    "subtask_id": subtask.get("id", ""),
                    "result": {
                        "answer": result.get("final_answer", ""),
                        "references": result.get("references", []),
                        "usage": result.get("usage", {}),
                        "message_count": result.get("message_count", 0),
                        "iterations": result.get("iterations", 0),
                    },
                }]
            },
            "swarm_subtasks_status": {
                subtask.get("id", ""): status
            },
            "timeout_occurred": timeout_occurred,
        }

    async def _synthesize_results(state: SupervisorState) -> dict:
        """节点: 综合 Worker 结果（Reduce 阶段，替代 coordinator 中的 synthesize + 引用统一 + 章节追加）"""
        contributions = state.get("swarm_contributions", {})
        session_id = state["session_id"]
        symptom_plan = _is_symptom_plan(state)
        evidence_only = _is_evidence_plan(state) or symptom_plan

        # 注入 thinking 回调
        if event_callback:
            def _on_think_synth(content, iteration):
                event_callback(Event(
                    type=EventType.AGENT_THINKING,
                    source_agent="lead_agent",
                    data={
                        "content": content,
                        "iteration": iteration,
                        "phase": "synthesize",
                        "title": "结果汇总",
                        "status": "running",
                    },
                ))
            def _on_think_done_synth(iteration, elapsed_seconds):
                event_callback(Event(
                    type=EventType.AGENT_THINKING_DONE,
                    source_agent="lead_agent",
                    data={
                        "iteration": iteration,
                        "elapsed_seconds": elapsed_seconds,
                        "phase": "synthesize",
                        "status": "completed",
                    },
                ))
            lead_agent.set_on_thinking(_on_think_synth)
            lead_agent.set_on_thinking_done(_on_think_done_synth)

        # 收集所有贡献的 answer 文本 + 引用统一（匹配原 swarm 的 _unify_swarm_references + _apply_renumber_map）
        completed_agents = []
        swarm_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        swarm_msg_count = 0

        # Step 1: 收集所有 Worker 的 references，按 doc_id 去重
        all_refs: Dict[str, Dict] = {}  # doc_id -> ref
        for agent_id, contribs in contributions.items():
            if contribs:
                completed_agents.append(agent_id)
            for contrib in contribs:
                # 累加 token
                u = contrib["result"].get("usage", {})
                swarm_usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                swarm_usage["completion_tokens"] += u.get("completion_tokens", 0)
                swarm_usage["total_tokens"] += u.get("total_tokens", 0)
                swarm_msg_count += contrib["result"].get("message_count", 0)
                # 收集 references
                refs = contrib["result"].get("references", [])
                for ref in refs:
                    doc_id = ref.get("doc_id", "")
                    if doc_id and (adaptive or evidence_only):
                        add_source(all_refs, ref)
                    elif doc_id and doc_id not in all_refs:
                        all_refs[doc_id] = ref

        evidence_status = None
        if adaptive:
            answers = [c["result"].get("answer", "") for group in contributions.values() for c in group]
            # 词面核对使用与本轮检索一致的主诉和已选择的伴随症状，避免把口语当成资料缺失。
            focus = confirmed_symptoms(state) if symptom_plan else state["question"]
            evidence_status = await adaptive.complete_swarm(focus, all_refs, answers)
        if evidence_only and initial_revision is not index_revision():
            # 两路取证跨过知识库更新时，避免拼接两个版本的资料。
            all_refs.clear()

        # Step 2: 按原始 index 排序后重新编号
        sorted_refs = sorted(all_refs.values(), key=lambda r: r.get("index", 0))
        swarm_citations = []
        doc_to_new_index: Dict[str, int] = {}
        for new_idx, ref in enumerate(sorted_refs, 1):
            ref_copy = dict(ref)
            ref_copy["index"] = new_idx
            swarm_citations.append(ref_copy)
            doc_to_new_index[ref.get("doc_id", "")] = new_idx

        # 每个子任务的引用编号独立，同一 Worker 的不同子任务都可能从 [1] 开始。
        from mediZJ.swarm.shared_context import SharedContext
        shared_ctx = SharedContext(session_id=session_id)
        shared_ctx.data["review_required"] = review_enabled
        if review_enabled and (not evidence_only or symptom_plan):
            shared_ctx.data["confirmed"] = state.get("collected_info") or ""
            shared_ctx.data["recent"] = [
                {"role": m["role"], "content": m["content"]}
                for m in (state.get("recent_history") or [])[-4:]
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")
                and isinstance(m.get("content"), str)
            ]
            shared_ctx.data["incomplete"] = "failed" in state.get("swarm_subtasks_status", {}).values()
        if adaptive:
            shared_ctx.data["evidence_status"] = evidence_status
        if evidence_only:
            shared_ctx.data["evidence_only"] = True
            shared_ctx.data["symptom_plan"] = symptom_plan
            # 低档只在通用生活方式问答中快速整理原文，不降低问诊或高档请求的推理设置。
            shared_ctx.data["quick_extract"] = (
                not symptom_plan and getattr(coordinator.llm_client, "reasoning_effort", None) == "low"
                and compact_allowed(lead_agent.answer_instructions)
                and not state.get("timeout_occurred") and evidence_status != "conflict"
                and len(contributions) == 2
                and all(c["result"].get("references") for group in contributions.values() for c in group)
            )
        if adaptive or review_enabled:
            shared_ctx.data["evidence"] = swarm_citations
        for agent_id, contribs in contributions.items():
            shared_ctx.agent_contributions[agent_id] = []
            from mediZJ.swarm.shared_context import Contribution
            for contrib in contribs:
                shared_ctx.agent_contributions[agent_id].append(Contribution(
                    agent_id=agent_id,
                    subtask_id=contrib.get("subtask_id", ""),
                    result=dict(contrib["result"]),  # 复制避免修改原数据
                ))

        # 各段正文使用自己的原始编号。
        _apply_renumber_to_contributions(shared_ctx, doc_to_new_index)

        timeout_occurred = state.get("timeout_occurred", False)
        reason = review_reason(state, swarm=True) if review_enabled else ""
        notes = [
            part.result["answer"].strip() for part in shared_ctx.get_contributions()
            if part.result.get("answer") and part.result["answer"].strip()
        ]
        # 用完整的专科笔记压缩撰稿。独立问题可由复核员直接整合。
        compact_notes = (
            short_budget and reason == "complex" and not evidence_only and not timeout_occurred
            and compact_allowed(lead_agent.answer_instructions) and not shared_ctx.data.get("incomplete")
            and evidence_status in (None, "retrieved") and bool(swarm_citations)
            and len(notes) == len(state.get("subtasks", [])) >= 2
            and all(len(note) <= 800 for note in notes)
            and not recent_urgent_history(state)
            and general_lifestyle_request({**state, "recent_history": []})
        )
        if compact_notes and not adaptive:
            # 经典策略只本地检查明显的分歧，不启动额外检索。
            conflict = await asyncio.to_thread(
                plan_followup, state["question"], [*swarm_citations, *({"content": n} for n in notes)],
            )
            if conflict and conflict[0] == "conflict":
                compact_notes = False
        review_notes_directly = compact_notes and not state.get("recent_history")
        if compact_notes and not review_notes_directly:
            shared_ctx.data["compact_synthesis"] = True
        # 无原文的指南查询不能让模型编造依据。超时也不发送半截草稿。
        local_draft = ""
        if (symptom_plan and short_budget and compact_allowed(lead_agent.answer_instructions)
                and not notes and not timeout_occurred and evidence_status in (None, "retrieved")
                and state.get("swarm_subtasks_status") == {"assess_risk": "completed", "search_knowledge": "completed"}):
            local_draft = grounded_draft(state, swarm_citations)
        final_answer = local_draft
        synthesis_started = time.monotonic()
        try:
            can_synthesize = not review_enabled or bool(swarm_citations if evidence_only else notes)
            if symptom_plan:
                # 无可用原文时只能说明限制、提醒就医。风险检查失败不能当作通过。
                can_synthesize = state.get("swarm_subtasks_status", {}).get("assess_risk") == "completed"
                if not can_synthesize:
                    reason = "safety"
            if not local_draft and not review_notes_directly and can_synthesize:
                synthesis = lead_agent.synthesize_results(
                    question=state["question"],
                    shared_context=shared_ctx,
                    timeout_occurred=timeout_occurred,
                    event_callback=None if reason else event_callback,
                )
                if review_enabled:
                    budget = _WEB_SYNTHESIS_TIMEOUT if short_budget else 90.0
                    if short_budget and evidence_only and not symptom_plan:
                        budget = _EVIDENCE_SYNTHESIS_TIMEOUT
                    final_answer = await asyncio.wait_for(synthesis, timeout=budget)
                else:
                    final_answer = await synthesis
        except asyncio.TimeoutError:
            if not review_enabled:
                raise
            timeout_occurred = True
            logger.warning("网页问答汇总超时，舍弃未完成的草稿")
            if event_callback:
                event_callback(Event(
                    type=EventType.AGENT_THINKING_DONE, source_agent="lead_agent",
                    data={"iteration": 2, "phase": "synthesize", "status": "failed",
                          "elapsed_seconds": round(time.monotonic() - synthesis_started, 1)},
                ))
        finally:
            if event_callback:
                lead_agent.set_on_thinking(None)
                lead_agent.set_on_thinking_done(None)

        # 剥离 followups 标记块（正文不得含标记，建议区单独使用）
        from mediZJ.swarm.swarm_coordinator import (
            filter_used_citations,
            parse_followups,
        )
        final_answer, followups = parse_followups(final_answer)
        if shared_ctx.data.get("compact_synthesis") and final_answer:
            _, citation_mismatch = screen_evidence(final_answer, swarm_citations)
            if citation_mismatch:
                # 保留已统一编号的笔记，让一次复核基于原材料重写。
                final_answer, followups = "", []
        merge_notes = review_enabled and not evidence_only and not final_answer.strip() and bool(notes)
        if merge_notes:
            # 复核只能另行给出完整修订，不能把内部笔记直接作为答复。
            final_answer = "\n\n".join(parse_followups(part)[0] for part in notes)
            if len(final_answer) > 4800:
                final_answer = ""
        if local_draft:
            # 本地草稿只引用已核过适用条件的原文，编码表等其他材料无需重复送审。
            swarm_citations = filter_used_citations(local_draft, swarm_citations)
        final_answer, keep_followups = await finalize_body(
            state, final_answer, swarm_citations, swarm_usage, reason, "lead_agent",
            excerpts=evidence_only and not symptom_plan and evidence_status != "conflict",
            merge_notes=merge_notes,
        )

        # 只保留正文真正引用过的来源：模型没标注 [N] 就不挂参考资料
        swarm_citations = filter_used_citations(final_answer, swarm_citations)

        # 程序化追加参考资料章节
        if swarm_citations:
            ref_section = coordinator.format_references_section(swarm_citations)
            if ref_section:
                reference_text = "\n" + ref_section
                final_answer += reference_text
                if event_callback:
                    event_callback(Event(
                        type=EventType.AGENT_CONTENT_DELTA,
                        source_agent="lead_agent",
                        data={"token": reference_text, "is_final": True},
                    ))

        if not temporary:
            # 保存用户问题到主会话
            await coordinator.short_term_memory.add_message(
                session_id=session_id,
                role="user",
                content=state["question"],
            )

            # 保存综合回复到主会话（用户真实看到的回答，与单 Agent / 闲聊对齐）
            await coordinator.short_term_memory.add_message(
                session_id=session_id,
                role="assistant",
                content=final_answer,
            )

        # 开启复核时，Worker 没有写入子会话，也不需要再逐个访问 Redis 清理它们。
        if not temporary and not review_enabled:
            for agent_id, contribs in contributions.items():
                for contrib in contribs:
                    sub_session_id = f"{session_id}:{agent_id}:{contrib.get('subtask_id', '')}"
                    memory = coordinator.short_term_memory
                    if getattr(memory, "storage_type", None) == "redis":
                        await asyncio.to_thread(memory.clear_session, sub_session_id)
                    else:
                        memory.clear_session(sub_session_id)

        return {
            "final_answer": final_answer,
            "citations": swarm_citations,
            "usage": swarm_usage,
            "agents_involved": completed_agents,
            "suggestions": (followups or coordinator.extract_suggestions(final_answer)) if keep_followups else [],
            "timeout_occurred": timeout_occurred,
            "swarm_metadata": {
                "num_subtasks": len(state.get("subtasks", [])),
                "completed_agents": completed_agents,
                "timeout": timeout_occurred,
            },
        }

    async def _finalize(state: SupervisorState) -> dict:
        """节点: 统一收尾（替代 coordinator._finalize）

        LTM 抽取不在此触发——统一由 coordinator.compose_result 负责，
        它把任务句柄交给调用方 await，异常可见且不会重复抽取。
        """
        start_time_str = state.get("start_time", "")
        try:
            start_time = datetime.fromisoformat(start_time_str) if start_time_str else datetime.now()
        except (ValueError, TypeError):
            start_time = datetime.now()

        end_time = datetime.now()
        total_time = (end_time - start_time).total_seconds()

        return {
            "total_time": total_time,
            "_swarm_finalized": True,
        }

    # ===== 条件路由函数 =====

    def _route_clarify(state: SupervisorState) -> str:
        """澄清路由：有 pending 问卷 → clarify_ask 挂起；否则 → 任务分解"""
        if state.get("clarify_pending"):
            return "clarify_ask"
        return "assess_decompose"

    def _route_by_subtask_count(state: SupervisorState) -> str:
        """根据子任务数量路由"""
        subtasks = state.get("subtasks", [])
        if len(subtasks) == 1:
            return "single"
        elif len(subtasks) >= 2:
            return "swarm"
        else:
            return "fallback"

    def _fan_out_to_workers(state: SupervisorState) -> List[Send]:
        """Send API 扇出（Map 阶段）"""
        subtasks = state.get("subtasks", [])
        session_id = state["session_id"]
        logger.info(f"[SupervisorGraph] Send fan-out: {len(subtasks)} Workers")

        symptoms = confirmed_symptoms(state) if _is_symptom_plan(state) else ""
        evidence_only = _is_evidence_plan(state) or bool(symptoms)
        sends = []
        for st in subtasks:
            agent_id = st.get("assigned_agent", "consultation_agent")
            subtask_id = st["id"]
            sub_session_id = f"{session_id}:{agent_id}:{subtask_id}"
            question = symptoms or state["question"]
            if symptoms and agent_id == "diagnostic_agent":
                answers = state["clarify_rounds"][0]["answers"]
                question = f"{symptoms},{answers['q1']},{answers['q2']}"

            sends.append(Send(
                node="worker_executor",
                arg={
                    "subtask": st,
                    "evidence_only": evidence_only,
                    "agent_id": agent_id,
                    "sub_session_id": sub_session_id,
                    "session_id": session_id,
                    "question": question,
                    "collected_info": "" if symptoms else state.get("collected_info", ""),
                    "recent_history": [] if symptoms else state.get("recent_history", []),
                }
            ))

        return sends

    # ===== 构建图 =====

    builder = StateGraph(SupervisorState)

    # 注册节点
    builder.add_node("intent_classify", _intent_classify)
    builder.add_node("chat_reply", _chat_reply_node)
    builder.add_node("clarify_decide", _clarify_decide)
    builder.add_node("clarify_ask", _clarify_ask)
    builder.add_node("retrieve_memories", _retrieve_memories)
    builder.add_node("assess_decompose", _assess_decompose)
    builder.add_node("single_agent", _single_agent_node)
    builder.add_node("send_workers", _send_workers_node)
    builder.add_node("worker_executor", _worker_executor_node)
    builder.add_node("synthesize_results", _synthesize_results)
    builder.add_node("finalize", _finalize)

    # 边连接
    builder.add_edge(START, "intent_classify")

    # 意图路由：others（寒暄/无关话题）→ 非医疗直答；医疗 → 检索记忆 → 澄清 → 分解
    builder.add_conditional_edges(
        "intent_classify",
        route_by_intent,
        {
            "chat_reply": "chat_reply",
            "retrieve_memories": "retrieve_memories",
        }
    )

    # 先检索记忆（供澄清判断参考）→ 再澄清决策
    builder.add_edge("retrieve_memories", "clarify_decide")

    # clarify 多轮循环：decide → (有问卷) ask → decide；无问卷 → 任务分解
    builder.add_conditional_edges(
        "clarify_decide",
        _route_clarify,
        {
            "clarify_ask": "clarify_ask",
            "assess_decompose": "assess_decompose",
        }
    )
    builder.add_edge("clarify_ask", "clarify_decide")

    builder.add_edge("chat_reply", "finalize")

    # 条件路由：single / swarm / fallback
    builder.add_conditional_edges(
        "assess_decompose",
        _route_by_subtask_count,
        {
            "single": "single_agent",
            "swarm": "send_workers",
            "fallback": "single_agent",  # fallback 复用 single_agent 节点
        }
    )

    # 单 Agent / Fallback → finalize
    builder.add_edge("single_agent", "finalize")

    # Swarm: Send fan-out
    builder.add_conditional_edges(
        "send_workers",
        _fan_out_to_workers,
        {"worker_executor": "worker_executor"},
    )

    # Worker 完成 → synthesize
    builder.add_edge("worker_executor", "synthesize_results")
    builder.add_edge("synthesize_results", "finalize")
    builder.add_edge("finalize", END)

    # 编译：仅当启用 HITL（流式问卷）时才引入 checkpointer —— 按需引入 checkpoint
    if hitl_enabled:
        return builder.compile(
            checkpointer=MemorySaver(),
        )
    return builder.compile()


# ===== 辅助函数 =====

def _build_clarify_context(state: SupervisorState) -> str:
    """构建 clarify 决策阶段的上下文文本（个人档案/近期历史正文/历史案例计数）

    近期历史写入实际正文（最近 6 条、单条截断 300 字），供 LLM 判断
    已知信息是否已足够，避免重复追问用户已经说过的内容。
    """
    parts = []
    if state.get("personal_profile"):
        parts.append(f"## 用户档案\n{state['personal_profile']}")

    recent = state.get("recent_history") or []
    if recent:
        lines = []
        for msg in recent[-6:]:
            role = "用户" if msg.get("role") == "user" else "助手"
            content = (msg.get("content") or "").strip()
            if not content:
                continue
            if len(content) > 300:
                content = content[:300] + "…"
            lines.append(f"- {role}：{content}")
        if lines:
            parts.append(
                "## 近期对话（以下为已知信息，不得就其中已明确的内容重复追问）\n"
                + "\n".join(lines)
            )

    if state.get("similar_memories"):
        parts.append(f"历史相似案例: {len(state['similar_memories'])} 个")
    return "\n\n".join(parts) if parts else "无"


def _format_collected_answers(rounds: List[Dict[str, Any]]) -> str:
    """将已收集的问卷答案格式化为 LLM 可读文本（"问题文本: 答案"）

    用每轮 payload 中保存的 _questions_ref（Question 对象，含 header）还原
    问题文本，避免以 q0/q1 等内部 key 输出导致 LLM 无法关联问题而重复提问。
    """
    from mediZJ.core.tools.questionnaire import format_answers_for_llm

    if not rounds:
        return ""
    parts = []
    for r in rounds:
        payload = r.get("payload") or {}
        questions = (payload.get("questionnaire_data") or {}).get("questions") or payload.get("_questions_ref", [])
        answers = r.get("answers", {})
        formatted = format_answers_for_llm(questions, answers)
        if formatted:
            parts.append(formatted)
    return "\n".join(parts)


def _merge_clarify_info(rounds: List[Dict[str, Any]]) -> str:
    """汇总所有澄清轮次答案为 collected_info 文本（供 assess_decompose 注入）"""
    return _format_collected_answers(rounds)


def _apply_renumber_to_contributions(shared_ctx, indexes: Dict[str, int]) -> None:
    """按各个子任务的来源映射更新正文引用，避免编号相互覆盖。"""
    from mediZJ.swarm.citations import renumber_citations

    for contribs in shared_ctx.agent_contributions.values():
        for contrib in contribs:
            result = contrib.result
            if isinstance(result, dict) and isinstance(result.get("answer"), str):
                result["answer"] = renumber_citations(
                    result["answer"], result.get("references", []), indexes,
                )


def _inject_worker_callbacks(
    worker,
    agent_id: str,
    event_callback: Callable,
    stream_final_content: bool = False,
):
    """为 Worker 注入流式回调"""
    def _on_thinking(content, iteration):
        event_callback(Event(
            type=EventType.AGENT_THINKING,
            source_agent=agent_id,
            data={"content": content, "iteration": iteration},
        ))

    def _on_tool_step(tool_name, arguments, result, iteration, success, hit_count=None):
        event_callback(Event(
            type=EventType.AGENT_TOOL_STEP,
            source_agent=agent_id,
            data={
                "tool_name": tool_name,
                "arguments": {k: str(v)[:100] for k, v in arguments.items()}
                    if isinstance(arguments, dict) else str(arguments)[:100],
                "result": result,
                "iteration": iteration,
                "success": success,
                "hit_count": hit_count,
            },
        ))

    def _on_thinking_done(iteration, elapsed_seconds):
        event_callback(Event(
            type=EventType.AGENT_THINKING_DONE,
            source_agent=agent_id,
            data={"iteration": iteration, "elapsed_seconds": elapsed_seconds},
        ))

    def _on_content_token(token):
        event_callback(Event(
            type=EventType.AGENT_CONTENT_DELTA,
            source_agent=agent_id,
            data={"token": token, "is_final": True},
        ))

    worker.set_on_thinking(_on_thinking)
    worker.set_on_tool_step(_on_tool_step)
    worker.set_on_thinking_done(_on_thinking_done)
    worker.set_on_content_token(
        _on_content_token if stream_final_content else None
    )


def _cleanup_worker_callbacks(worker):
    """清理 Worker 的流式回调"""
    worker.set_on_thinking(None)
    worker.set_on_tool_step(None)
    worker.set_on_thinking_done(None)
    worker.set_on_content_token(None)
