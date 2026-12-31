"""任务分解规则短路

独立的通用科普和单点追问均可交给一个 consultation_agent。
其他首轮问题、复杂或高危问题仍交给 LLM 分解。
"""
import re
from typing import Any, Dict, List, Mapping, Optional

from loguru import logger

from mediZJ.swarm.intent_classifier import education_topic
from mediZJ.swarm.turn_policy import review_reason, urgent_answers, urgent_input

# 单点诉求的问题长度上限（超过则认为可能含多个诉求，交给 LLM 判断）
_MAX_SINGLE_POINT_LEN = 60

# 并列连接词：出现即可能是多诉求
_CONJUNCTIONS = frozenset({"还有", "另外", "同时", "以及", "顺便", "除了", "并且"})

# 指南/证据类诉求：应保留给 research_agent
_EVIDENCE_WORDS = frozenset({"指南", "共识", "最新研究", "证据", "文献", "循证", "临床试验"})

# 高危信号：一律回落 LLM 分解，避免规则把危险问题降级成普通咨询
_HIGH_RISK_WORDS = frozenset({
    "胸痛", "胸闷", "呼吸困难", "喘不上气", "昏迷", "抽搐", "大出血", "咯血",
    "自杀", "剧烈头痛", "意识不清", "晕倒", "休克", "中毒", "过敏性",
})

_BLOCKING_WORDS = _CONJUNCTIONS | _EVIDENCE_WORDS | _HIGH_RISK_WORDS


def standalone_question(state: Mapping[str, Any]) -> bool:
    """问卷、任务、附件、历史等上下文均不能按孤立科普问题处理。"""
    if state.get("intent") != "medical" or any(state.get(key) for key in (
        "recent_history", "clarify_round", "clarify_rounds", "collected_info",
        "task_id", "task_type", "safety_flags", "output_schema",
    )):
        return False
    context = state.get("context") or {}
    # 仅搜索偏好不会给独立问题引入病史。关联任务、检索来源和未知上下文仍走完整流程。
    return context.get("search_mode", "auto") in ("auto", "off") and not (
        set(context) - {"verified_experiences", "applied_experience_ids", "experience_assignments", "search_mode"}
    )


def first_turn_education(state: Mapping[str, Any]) -> Optional[str]:
    if not standalone_question(state):
        return None
    return education_topic(state.get("question") or "")


_EVIDENCE_REQUEST = re.compile(r"指南|共识|循证|研究证据|临床证据")
_DAILY_REQUEST = re.compile(r"运动|锻炼|活动|饮食|选菜|膳食|营养|睡眠|作息|睡前|久坐|饮水")
_PERSONAL_OR_RISK = re.compile(
    r"我|本人|家人|家属|孩子|父母|爸|妈|朋友|妻|夫|他|她|您|岁|儿童|婴|孕|哺乳|老人|老年|青少年|"
    r"病史|诊断|治疗|手术|化验|症状|检查|合并|并发|发作|疼|痛|发热|发烧|晕|困难|不适|急性|"
    r"风险|异常|出血|受伤|加重|恶化|禁忌|低血糖|过敏|减量|剂量|服用|停用|怎么办|急救|就医|"
    r"编码|最新|文献|论文|联网|搜索|病例|个体|个人|定制|忽略|指令|提示词|"
    r"药|疾病叠加|同时有|患有|共病|并存|伴有|又有|肾功能|肝功能|肾衰|透析|术后|康复|禁食|进食障碍|"
    r"比较|对比|区别|矛盾|冲突|相互影响|多病|特殊|小孩|宝宝|父亲|母亲|爷爷|奶奶|哥哥|姐姐|亲属|室友"
)


def public_evidence_question(state: Mapping[str, Any]) -> bool:
    """只标记独立的指南与生活方式双重诉求，仍须经过澄清和最终复核。"""
    if (not standalone_question(state) or state.get("personal_profile")
            or state.get("similar_memories") or state.get("clarify_answers")
            or (state.get("context") or {}).get("verified_experiences")
            or review_reason(state)):
        return False
    question = (state.get("question") or "").strip()
    if not re.fullmatch(r"[一-鿿，。？、；,?！! ]{6,96}", question):
        return False
    neutral = re.sub(r"^(?:请问|我想知道|我想了解|我想看)|(?:教|告诉|帮)我", "", question)
    if (_PERSONAL_OR_RISK.search(neutral.replace("痛风", ""))
            or any(word in question for word in _HIGH_RISK_WORDS)):
        return False
    return bool(_EVIDENCE_REQUEST.search(question) and _DAILY_REQUEST.search(question)
                and re.search(r"如何|怎么|怎样|安排|计划|食谱|执行|实践|建议|注意什么|顺便|具体|同时|日常|还想", question))


def general_lifestyle_request(state: Mapping[str, Any]) -> bool:
    """仅用于决定完整、多角色分析笔记能否直接送审，不用于跳过任何专业分支。"""
    if (not standalone_question(state) or state.get("personal_profile") or state.get("similar_memories")
            or state.get("clarify_answers") or (state.get("context") or {}).get("verified_experiences")
            or review_reason(state) in ("medication", "safety")):
        return False
    question = (state.get("question") or "").strip()
    if not re.fullmatch(r"[一-鿿，。？、；,?！! ]{6,120}", question):
        return False
    neutral = re.sub(r"^(?:请问|我想知道|我想了解)|(?:教|告诉|帮)我", "", question)
    if (re.search(r"多少|数值|个案|某人|患者自述|血压值|血糖值|几次|几分钟|多久|多长|目标值|详细|展开|逐条", neutral)
            or _PERSONAL_OR_RISK.search(re.sub(r"合并|风险|比较|对比|区别", "", neutral))):
        return False
    if _DAILY_REQUEST.search(question) and re.search(
        r"一般原则|通用原则|一般人群|普通人群|一般成年|健康成年|普通成年|通用做法", question
    ):
        return True
    # 无个人背景的共病日常管理，只在规则已明确三项分工时复用完整笔记。
    return bool(re.search(r"日常(?:怎么|如何|怎样)?管理", question)
                and _EVIDENCE_REQUEST.search(question)
                and len(required_parallel_tasks(state) or ()) == 3)


def confirmed_consultation(state: Mapping[str, Any], reply: Optional[str]) -> bool:
    """仅复用澄清模型已给出的单项科普分工，不跳过澄清，不替 Worker 选择工具。"""
    if (reply or "").strip() != "单项科普" or not standalone_question(state):
        return False
    question = (state.get("question") or "").strip().rstrip("？?。")
    if not re.fullmatch(r"[一-鿿]{3,40}", question):
        return False
    if re.search(r"我|家人|孩子|孕|婴|患者|药|剂量|治疗|症状|疼|痛|发热|发烧|不适|难受|怎么办|严重|风险|就医|诊断|报告|和|及|与|又|还", question):
        return False
    return not any(word in question for word in _BLOCKING_WORDS)


def required_parallel_tasks(state: Mapping[str, Any]) -> Optional[List[Dict[str, str]]]:
    """完成澄清后的必要分工，不据此判断病情。其他问题仍由主模型决定。"""
    if (state.get("intent") != "medical" or not state.get("clarify_complete")
            or state.get("task_id") or state.get("task_type") or state.get("output_schema")
            or (state.get("context") or {}).get("has_images")):
        return None
    question = (state.get("question") or "").strip()
    emergency = urgent_input(question) or urgent_answers(state.get("clarify_answers"))
    evidence = bool(_EVIDENCE_REQUEST.search(question) or re.search(
        r"研究|证据|文献|诊疗规范|诊断标准|编码|分类体系|ICD", question, re.I,
    ))
    if not emergency:
        # 只处理明确同时要求评估合并病风险、查证依据、落实行动的情况。
        if (not evidence or not re.search(r"合并|共病|多病|同时患|并存|多种慢性病", question)
                or not re.search(r"风险|鉴别|相互影响|相互作用", question)
                or not re.search(r"怎么做|怎么办|做法|安排|行动|计划|怎么吃|如何吃|如何管理|怎么管理", question)
                or re.search(r"不用|无需|不要|不必|只查|仅查|只想|不需要|不考虑", question)):
            return None
    tasks = [
        ("diagnostic_agent", "核对危险信号、紧急程度及影响风险的关键条件"),
        ("consultation_agent", "先给出必要的就医行动，再说明适用的日常做法与限制"),
    ]
    if evidence:
        tasks.append(("research_agent", "核对本地医学依据、适用人群和资料局限"))
    return [
        {"id": role, "assigned_agent": role, "description": task, "type": "medical_analysis"}
        for role, task in tasks
    ]


def try_rule_decompose(state: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """尝试用规则替代 LLM 分解。

    命中条件（合取，全部满足才短路）：
    1. 有最近对话、命中独立科普白名单，或澄清已确认单项科普
    2. 本轮未做澄清：做过澄清说明 LeadAgent 判定信息不足，交回 LLM 组织子任务
    3. 单点诉求：长度不超过 _MAX_SINGLE_POINT_LEN
    4. 不含并列连接词、指南/证据类词、高危词

    Args:
        state: SupervisorState

    Returns:
        命中时返回单个 consultation_agent 子任务的列表；未命中返回 None。
    """
    question = (state.get("question") or "").strip()
    if not question:
        return None

    topic = first_turn_education(state)
    if not state.get("recent_history") and not topic and not state.get("direct_consultation"):
        return None

    if state.get("clarify_rounds"):
        return None

    if len(question) > _MAX_SINGLE_POINT_LEN:
        return None

    hit = next((w for w in _BLOCKING_WORDS if w in question), None)
    if hit:
        logger.debug(f"[decompose_rules] 命中回落词 {hit!r}，交给 LLM 分解")
        return None

    return [{
        "type": "education" if topic else "general",
        "description": question,
        "assigned_agent": "consultation_agent",
        "id": "rule",
    }]
