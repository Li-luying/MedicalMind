"""对医疗回答做本地证据筛查，必要时另起一次无工具、限时的复核。"""
import asyncio
import json
import re
from typing import Any, Mapping

from loguru import logger

from mediZJ.core.llm_client import LLMClient
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.lgraph.decompose_rules import public_evidence_question
from mediZJ.swarm.citations import CITATION_RE, citation_spans, filter_used_citations, normalize_citations, used_citation_indexes
from mediZJ.swarm.turn_policy import WARNING, review_reason, urgent_input

_REVIEW_TIMEOUT = 8.0
_NUMBER_UNIT = re.compile(r"(?<![\d.])\d+(?:\.\d+)?\s*(?:mg|ml|mmhg|毫克|毫升|微克|%|％|片|粒|小时|分钟|克|次)", re.I)
_UNCERTAIN = "部分资料不足以核实对应说法，相关引用已移除。"
_PARTIAL = "部分建议缺少可核实的依据，已省略。"
_DEPENDENT = re.compile(r"前述|以上所述|上述|前者|后者|同上|该方法|这种情况|否则|如上|另见|第[一二三四五六\d]+[项条点]")
_RESTRICTION = re.compile(r"不宜|不适合|不能|禁忌|谨慎|避免|慎用|停止|不得|切勿|禁止|就医|急救|危险|仅限|除非|前提|医生|禁用|过敏")
_UNSAFE_FORMAT = re.compile(r"[\n\r<>\x60]|https?:|]\(", re.I)
_FALLBACK = {
    "safety": WARNING,
    "medication": "这次未能核实用药建议。请先向医生或药师确认，不要仅凭本次对话自行调整用药。",
    "complex": "这次未能完成建议复核，请稍后重试。如有不适或症状加重，请及时就医。",
}


def _quantities(text: str) -> set[str]:
    return {"".join(m.group().lower().split()).replace("％", "%") for m in _NUMBER_UNIT.finditer(text)}


def _terms(text: str) -> set[str]:
    return {s[i:i+2] for s in re.findall(r"[一-鿿]{2,}", text) for i in range(len(s) - 1)} - {
        "建议", "可以", "需要", "注意", "避免", "患者", "应该", "保持", "一般", "情况",
    }


def _preceding_claim(text: str, offset: int) -> str:
    # 只看标注前的陈述，兼容“正文[1]。”和“正文。[1]”。避免从整篇回答反向匹配。
    nearby = CITATION_RE.sub("", text[max(0, offset-800):offset]).rstrip(" 。！？\n\t；")
    return re.split(r"[。！？\n；]", nearby)[-1].strip()


def screen_evidence(answer: str, refs: list[dict[str, Any]]) -> tuple[str, bool]:
    """逐处筛查无效编号、明显无关或数量不符的引用。词语重叠本身不是事实证明。"""
    text = normalize_citations(answer, refs)
    used = filter_used_citations(text, refs)
    passages = {r["index"]: str(r.get("content") or r.get("snippet") or "") for r in used}
    terms = {n: _terms(body) for n, body in passages.items()}
    quantities = {n: _quantities(body) for n, body in passages.items()}
    missing = any(not ids or any(n not in passages for n in ids) for _, _, ids in citation_spans(answer))
    pieces = []
    cursor = 0
    for start, end, indexes in citation_spans(text):
        clause = _preceding_claim(text, start)
        keywords = _terms(clause)
        valid = [n for n in indexes if clause and passages.get(n, "").strip()
                 and (len(keywords) < 3 or keywords.intersection(terms[n]))]
        if _quantities(clause) - {amount for n in valid for amount in quantities[n]}:
            valid = []
        if valid != indexes:
            missing = True
            pieces.append(text[cursor:start])
            if valid:
                pieces.append("[" + ",".join(map(str, valid)) + "]")
            cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces), missing


def _select_sources(draft: str, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """优先送审引过的段落。最终回答只能引用复核实际看到的片段。"""
    claims = [(_preceding_claim(draft, pos), ids) for pos, _, ids in citation_spans(draft)]
    cited = used_citation_indexes(draft)
    excerpts = []
    for ref in sorted(refs, key=lambda r: r.get("index") not in cited)[:6]:
        index = ref.get("index")
        body = str(ref.get("content") or ref.get("snippet") or "")
        if len(body) > 1200:
            quote = " ".join(clause for clause, ids in claims if index in ids) or draft
            keywords = _terms(quote)
            windows = (body[i:i+1200] for i in range(0, len(body), 950))
            body = max(windows, key=lambda chunk: len(keywords.intersection(_terms(chunk))))
        if body.strip():
            excerpts.append({"index": index, "content": body})
    return excerpts


def _review_payload(state: Mapping[str, Any], reason: str, draft: str, refs: list[dict[str, Any]]) -> str:
    """只提供本次已有资料和必要的近轮背景，不引入额外个人档案或外部服务。"""
    return json.dumps({
        "focus": reason,
        "question": state["question"][:4000],
        "confirmed": (state.get("collected_info") or "")[:1500],
        "recent": [{"role": m["role"], "content": str(m.get("content", ""))[:500]}
                   for m in (state.get("recent_history") or [])[-4:]
                   if isinstance(m, dict) and m.get("role") in ("user", "assistant")],
        "sources": refs,
        "draft": draft,
    }, ensure_ascii=False)


def _reviewed_points(
    verdict: dict[str, Any], refs: list[dict[str, Any]], draft: str,
) -> str:
    """只按复核员明确标为可分离的完整要点取舍，不剪切散文中的原句或条件。"""
    points = verdict.get("points")
    if (set(verdict) != {"decision", "points"} or not isinstance(points, list)
            or not 1 <= len(points) <= 6):
        raise ValueError("invalid points")
    retained: list[str] = []
    partial = False
    for point in points:
        if (not isinstance(point, str) or not point.strip() or len(point) > 500
                or _UNSAFE_FORMAT.search(point)
                or _DEPENDENT.search(point) or review_reason({"question": point})):
            raise ValueError("non-independent point")
        point = point.strip()
        text, missing = screen_evidence(point, refs)
        cited = filter_used_citations(text, refs)
        # 不得只核对末尾的短句却连带放行前后无引文的内容。
        claims = CITATION_RE.sub("", point).strip("。！？ ")
        markers = list(citation_spans(point))
        terms = _terms(claims)
        if (missing or not cited or not markers or not terms
                or point[markers[-1][1]:].strip("。！？ ") or re.search("[。！？]", claims)
                or any(len(terms & _terms(r["content"])) < min(2, len(terms)) for r in cited)
                or _quantities(text) - _quantities(draft)
                or _quantities(text) - _quantities(" ".join(r["content"] for r in cited))):
            if _RESTRICTION.search(point) or urgent_input(point):
                raise ValueError("cannot remove safety qualification")
            partial = True
            continue
        if text not in retained:
            retained.append(text)
    if not retained:
        raise ValueError("no verified point")
    body = "\n".join(f"- {point}" for point in retained)
    return body + "\n\n" + _PARTIAL if partial else body


async def review_answer(
    client: LLMClient, state: Mapping[str, Any], reason: str, draft: str,
    refs: list[dict[str, Any]], usage: dict[str, int],
) -> tuple[str, bool]:
    """返回可展示正文和原追问能否保留。高风险复核失败时不放行未核实的草稿。"""
    if reason:
        refs = _select_sources(draft, refs)
    text, missing = screen_evidence(draft, refs)
    if not reason:
        return (text + "\n\n" + _UNCERTAIN if missing else text), not missing

    try:
        independent = (
            reason == "complex" and bool(refs) and public_evidence_question(state)
            and not state.get("timeout_occurred")
            and not review_reason({"question": draft})
        )
        reviewer = client.with_reasoning_effort("none")
        policy = PromptLoader.load("swarm/answer_review.j2")
        if independent:
            policy += "\n" + PromptLoader.load("swarm/review_points.j2")
        response = await asyncio.wait_for(reviewer.chat_with_tools(
            messages=[
                {"role": "system", "content": policy},
                {"role": "user", "content": _review_payload(state, reason, draft, refs)},
            ],
            tools=None, temperature=0, max_tokens=1400, response_format={"type": "json_object"},
        ), timeout=_REVIEW_TIMEOUT)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] = usage.get(key, 0) + (response.usage or {}).get(key, 0)
        if response.finish_reason != "stop" or response.tool_calls:
            raise ValueError("incomplete review")
        verdict = json.loads(response.content or "")
        decision = verdict["decision"]
        if independent and decision == "points":
            text = _reviewed_points(verdict, refs, draft)
        elif decision == "keep":
            if missing or not text.strip():
                raise ValueError("unsupported claim")
        elif decision in ("revise", "clarify"):
            revision = verdict["answer"]
            if not isinstance(revision, str) or not revision.strip() or "<!--" in revision:
                raise ValueError("invalid revision")
            text, missing = screen_evidence(revision.strip(), refs)
            if missing or _quantities(text) - _quantities(draft):
                raise ValueError("unverified addition")
        else:
            raise ValueError("unexpected verdict")
        if reason == "medication":
            evidence = " ".join(ref["content"] for ref in filter_used_citations(text, refs))
            if _quantities(text) - _quantities(evidence):
                raise ValueError("unsupported medication quantity")
            if not evidence and not re.search(r"(?:没有|未能|未检索|没有找到|暂未|缺少|缺乏|无法).{0,15}(?:资料|来源|依据|核实|证据|检索)", text):
                text = "本轮没有可引用的用药资料，以下仅为一般说明。\n\n" + text
        if (reason == "safety" or urgent_input(state.get("question", ""))) and not re.search(
                "急诊|急救|及时就医|立即就医", text):
            text = WARNING + "\n\n" + text
        return text, decision == "keep"
    except Exception as exc:
        logger.warning("医疗建议复核未完成 ({})", type(exc).__name__)
        return _FALLBACK[reason], False
