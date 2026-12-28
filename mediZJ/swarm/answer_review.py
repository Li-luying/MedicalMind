"""对医疗回答做本地证据筛查，必要时另起一次无工具、限时的复核。"""
import asyncio
import json
import re
from typing import Any, Mapping

from loguru import logger

from mediZJ.core.llm_client import LLMClient
from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.lgraph.decompose_rules import public_evidence_question
from mediZJ.lgraph.symptom_intake import confirmed_symptoms
from mediZJ.swarm.citations import CITATION_RE, citation_spans, filter_used_citations, normalize_citations, used_citation_indexes
from mediZJ.swarm.turn_policy import WARNING, review_reason, urgent_input

_REVIEW_TIMEOUT = 8.0
_NUMBER_UNIT = re.compile(
    r"(?<![\d.])\d+(?:\.\d+)?(?:\s*[-~～–—至到]\s*\d+(?:\.\d+)?)?\s*"
    r"(?:mg|ml|mmhg|μg|kg|g\b|毫克|毫升|微克|%|％|片|粒|小时|分钟|克|次|天)", re.I,
)
_GUIDELINE = re.compile(r"指南|共识")
_GUIDELINE_GAP = re.compile(
    r"(?:未能查到|未能核实|未能核对|未找到|未检索到|未核实|未查到|无法核实|缺少|没有找到|不能确认)[^，,。]{0,16}(?:指南|共识)"
    r"|(?:指南|共识)(?:原文|资料|中|里)?(?:未提供|未涉及|未明确|未列出|未提及|未给出|不足|没有提供|没有提到)"
)
_SOURCE_LIMIT = "本轮引用的是一般资料，未核实到对应的指南原文。"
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
    return {
        re.sub(r"[~～–—至到]", "-", "".join(m.group().lower().split()).replace("％", "%"))
        for m in _NUMBER_UNIT.finditer(text)
    }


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
            kind = "clinical_guideline" if ref.get("type") == "clinical_guideline" else "general"
            excerpts.append({
                "index": index, "type": kind, "content": body,
                "disease": str(ref.get("disease") or "")[:80],
            })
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


def _claims_unverified_guideline(text: str, refs: list[dict[str, Any]]) -> bool:
    """一条资料能支持日常做法，不代表它能证明这是指南建议。"""
    if not _GUIDELINE.search(text):
        return False
    guideline_ids = {r["index"] for r in refs if r.get("type") == "clinical_guideline"}
    # 与 _preceding_claim 一致，标注可以紧跟句号。按整段解析以排除链接、代码等伪标注。
    markers = iter(citation_spans(text))
    marker = next(markers, None)
    start = 0
    for boundary in re.finditer(r"[。！？\n]|\Z", text):
        end = boundary.end()
        supported = False
        while marker:
            pos, stop, ids = marker
            if pos >= end and (boundary[0] == "\n" or text[end:pos].strip(" \t")):
                break
            supported |= bool(guideline_ids.intersection(ids))
            end = max(end, stop)
            marker = next(markers, None)
        sentence = text[start:end]
        if not supported and _GUIDELINE.search(sentence) and not _GUIDELINE_GAP.search(sentence):
            return True
        start = end
    return False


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
        if (missing or not cited or not markers or not terms or _claims_unverified_guideline(text, refs)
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


def _candidate_lines(refs: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """不剪切原句，不从长文截取片段后直接展示，不允许用药、数字与依赖上下文的行。"""
    lines: list[tuple[int, str]] = []
    seen: set[str] = set()
    for ref in refs[:6]:
        body = ref.get("content", "")
        if not body or len(body) > 1600:
            continue
        for raw in body.splitlines():
            line = re.sub(r"^(?:[-*] |[0-9]{1,2}[.、] *)", "", raw.strip())
            if (not 8 <= len(line) <= 110 or line in seen or _UNSAFE_FORMAT.search(line)
                    or _DEPENDENT.search(line) or line.endswith(("：", ":", "，", "…"))
                    or re.match(r"(?:类型|方式|频率|强度|剂量|注意|方法|时间|适用|禁忌|其他|例如|如)[：:]", line)
                    or re.search(r"[0-9a-zA-Z０-９#@\[\]【】|]|药|治疗|剂量|处方|诊断|急性|手术|每日|每天|每周", line)
                    or review_reason({"question": line})):
                continue
            seen.add(line)
            lines.append((ref["index"], line))
            if len(lines) >= 36:
                return lines
    return lines


async def review_excerpts(
    client: LLMClient, state: Mapping[str, Any], refs: list[dict[str, Any]], usage: dict[str, int],
) -> tuple[str, bool]:
    """通用科普汇总超时后，复核员只能选取服务端已有整行，不能新写临床结论。"""
    if not public_evidence_question(state) or state.get("timeout_occurred"):
        return _FALLBACK[review_reason(state, swarm=True)], False
    if not refs:
        return "本轮没有找到可核对的本地依据。请补充指南名称或适用人群后再试。", False
    try:
        lines = _candidate_lines(refs)
        if not lines:
            return _FALLBACK["complex"], False
        payload = json.dumps({
            "question": state["question"],
            "sources": [{"index": r["index"], "content": r["content"]} for r in refs[:6]
                        if len(r.get("content", "")) <= 1600],
            "candidates": [{"id": i, "source": n, "text": text}
                           for i, (n, text) in enumerate(lines, 1)],
        }, ensure_ascii=False)
        response = await asyncio.wait_for(
            client.with_reasoning_effort("none").chat_with_tools(
                messages=[
                    {"role": "system", "content": PromptLoader.load("swarm/review_excerpts.j2")},
                    {"role": "user", "content": payload},
                ],
                tools=None, temperature=0, max_tokens=100, response_format={"type": "json_object"},
            ), timeout=_REVIEW_TIMEOUT,
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] = usage.get(key, 0) + (response.usage or {}).get(key, 0)
        verdict = json.loads(response.content or "")
        ids = verdict["use"]
        if (response.finish_reason != "stop" or response.tool_calls or response.malformed_tool_text
                or set(verdict) != {"use"} or not isinstance(ids, list) or not 1 <= len(ids) <= 3
                or any(type(i) is not int or i < 1 or i > len(lines) for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("invalid excerpt verdict")
        body = "\n".join(f"- {line} [{n}]" for n, line in (lines[i-1] for i in ids))
        return "暂时无法汇总，以下为已核对的本地资料摘录。\n\n" + body, False
    except Exception as exc:
        logger.warning("资料摘录复核未完成 ({})", type(exc).__name__)
        return _FALLBACK["complex"], False


async def review_answer(
    client: LLMClient, state: Mapping[str, Any], reason: str, draft: str,
    refs: list[dict[str, Any]], usage: dict[str, int],
    *, allow_excerpts: bool = False, merge_notes: bool = False, answer_style: str = "auto",
) -> tuple[str, bool]:
    """返回可展示正文和原追问能否保留。高风险复核失败时不放行未核实的草稿。"""
    public = reason == "complex" and public_evidence_question(state)
    recover = allow_excerpts and public and state.get("evidence_plan") is True
    if reason and not draft.strip():
        if recover:
            return await review_excerpts(client, state, refs, usage)
        return _FALLBACK[reason], False
    original_refs = refs
    if reason:
        refs = _select_sources(draft, refs)
    text, missing = screen_evidence(draft, refs)
    if not reason:
        return (text + "\n\n" + _UNCERTAIN if missing else text), not missing

    draft_risk = review_reason({"question": draft}) if public else ""
    full_sources = public and bool(refs) and not state.get("timeout_occurred")
    independent = full_sources and not draft_risk and not merge_notes
    deadline = asyncio.get_running_loop().time() + _REVIEW_TIMEOUT
    decision = None
    try:
        reviewer = client.with_reasoning_effort("none")
        policy = PromptLoader.render("swarm/answer_style.j2", style=answer_style)
        symptoms = confirmed_symptoms(state)
        policy += "\n" + PromptLoader.render("swarm/answer_review.j2", symptoms=symptoms)
        if public:
            policy += "\n" + PromptLoader.load("swarm/review_sources.j2")
        if independent:
            policy += "\n" + PromptLoader.load("swarm/review_points.j2")
        if merge_notes:
            policy += "\n" + PromptLoader.load("swarm/review_notes.j2")
        if missing:
            # 复核前已能确定草稿有引文不合格。让同一次复核修正，发布前仍按原规则逐条检查。
            policy += "\n" + PromptLoader.load("swarm/review_mismatch.j2")
        response = await asyncio.wait_for(reviewer.chat_with_tools(
            messages=[
                {"role": "system", "content": policy},
                {"role": "user", "content": _review_payload(state, reason, draft, refs)},
            ],
            tools=None, temperature=0, max_tokens=1400, response_format={"type": "json_object"},
        ), timeout=_REVIEW_TIMEOUT)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[key] = usage.get(key, 0) + (response.usage or {}).get(key, 0)
        if response.finish_reason != "stop" or response.tool_calls or response.malformed_tool_text:
            raise ValueError("incomplete review")
        verdict = json.loads(response.content or "")
        decision = verdict["decision"]
        if merge_notes and decision not in ("revise", "clarify"):
            raise ValueError("internal notes cannot be published")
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
        if symptoms:
            # 未报告问卷中的危险信号不能证明低危。复核改写同样不能补出病情。
            if re.search(r"低危|低风险|风险(?:很|较)?低|无须就医|无需就医", text):
                raise ValueError("unsupported risk assessment")
            if "恶心" not in symptoms and any(
                re.search(r"(?:你|您|头痛|头疼)(?:还|也)?(?:伴有?|有|出现)恶心", clause)
                and not re.search(r"如果|若|一旦|是否|有无|可能|[?？]", clause)
                for clause in re.split(r"[。！；\n]", text)
            ):
                raise ValueError("unconfirmed symptoms")
        if public:
            if _claims_unverified_guideline(text, refs):
                raise ValueError("unsupported guideline attribution")
            cited = filter_used_citations(text, refs)
            if (cited and not any(r["type"] == "clinical_guideline" for r in cited)
                    and not _GUIDELINE_GAP.search(text)):
                text = _SOURCE_LIMIT + "\n\n" + text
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
        # 编号错配等导致整份改写不可用时，只有通用问题可利用剩余时间核实原文整行。
        # 不重试超时、服务异常或不完整回复，不让复核预算叠加。
        remaining = deadline - asyncio.get_running_loop().time()
        if (recover and full_sources and draft_risk in ("", "complex") and isinstance(exc, ValueError)
                and decision in ("keep", "revise", "points") and remaining >= 1.5):
            try:
                return await asyncio.wait_for(
                    review_excerpts(client, state, original_refs, usage), timeout=remaining,
                )
            except asyncio.TimeoutError:
                pass
        return _FALLBACK[reason], False
