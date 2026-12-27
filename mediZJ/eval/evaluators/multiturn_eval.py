"""同组顺序问答。按有标注的追问记分，确定性匹配后按需逐项评审。"""

import asyncio
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from typing import Any

from ..config import metric_status
from ..datasets import (
    Record,
    annotated,
    check_predictions,
    fingerprint,
    load_cases,
    validate_cases,
)
from ..helpers import (
    InvalidReply,
    checked_answer,
    collect_cases,
    isolated_coordinator,
    make_session_id,
)

_GENERATION_DETAILS = {
    "timeout": "回答超时",
    "workflow_error": "问答流程返回错误",
    "empty_answer": "回复正文为空",
    "tool_repair": "工具格式重答失败",
    "tool_markup": "回复含工具标记，已拦截",
    "upstream": "前一轮生成失败，本轮未执行",
}

_FAILURES = (
    "missing_fact",
    "wrong_subject",
    "stale_state",
    "irrelevant",
    "contradiction",
)


def _norm(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).casefold().split())


def _check_keywords(answer: str, expected_keywords: list[str]) -> Record:
    text = _norm(answer)
    matched, missing = [], []
    conflict = False
    for word in dict.fromkeys(expected_keywords):
        key = _norm(word)
        pattern = (r"(?<!\d)" if key[0].isdigit() else "") + re.escape(key)
        if key[-1].isdigit():
            pattern += r"(?!\d)"
        if re.search(pattern, text):
            matched.append(word)
            if re.search(
                r"(?:没有|不是|否认|未曾|并无|未提及|不记得|不存在).{0,6}" + pattern,
                text,
            ):
                conflict = True
        else:
            missing.append(word)
    return {
        "hit": bool(matched) and not missing,
        "conflict": conflict,
        "matched": matched,
        "missing": missing,
        "hit_rate": len(matched) / max(1, len(matched) + len(missing)),
    }


def _checks(turn: Record) -> list[str]:
    return turn.get("context_checks") or [
        turn.get("annotation")
        or "正确关联前文中的" + "、".join(turn["expect_context_keywords"])
    ]


def _use_keywords(turn: Record, answer: str, kw: Record) -> bool:
    # 当前问题已明说的词、照抄、否定、状态更新或复杂标注都必须独立复核。
    return bool(
        not turn.get("require_judge")
        and len(_checks(turn)) == 1
        and kw["hit"]
        and not kw["conflict"]
        and len(_norm(answer)) >= 12
        and any(_norm(word) not in _norm(turn["content"]) for word in kw["matched"])
    )


def _parse_judge(data: Any, size: int) -> Record:
    if not isinstance(data, dict):
        raise ValueError("缺少 Judge 结果")
    met = data.get("met")
    if (
        not isinstance(met, list)
        or len(met) != size
        or any(type(v) is not bool for v in met)
    ):
        raise ValueError("Judge 检查项数量或类型错误")
    if (
        type(data.get("consistent")) is not bool
        or type(data.get("relevant")) is not bool
    ):
        raise ValueError("Judge 一致性或相关性字段无效")
    passed = all(met) and data["consistent"] and data["relevant"]
    if data.get("error") not in (("none",) if passed else _FAILURES):
        raise ValueError("Judge 结论与分项冲突")
    return {k: data[k] for k in ("met", "consistent", "relevant", "error")}


async def _llm_judge_context(
    llm_client: Any,
    history: list[Record],
    current_question: str,
    answer: str,
    checks: list[str],
) -> Record:
    from mediZJ.core.prompt_loader import PromptLoader

    payload = {
        "history": history,
        "question": current_question,
        "answer": answer,
        "checks": checks,
    }
    response = await llm_client.chat(
        [
            {
                "role": "system",
                "content": PromptLoader.load("evaluation/context_judge.j2"),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
        max_tokens=1200,
    )
    return _parse_judge(json.loads(response), len(checks))


def _audit(case_id: str, index: int, percent: int) -> bool:
    return int(fingerprint([case_id, index])[:8], 16) % 100 < percent


async def _run_multiturn_case(
    coordinator: Any,
    case_id: str,
    turns: list[Record],
    session_id: str,
    *,
    judge: Any = None,
    audit_percent: int = 20,
    timeout: float = 180,
) -> list[Record]:
    from mediZJ.core.tool_markup import ToolMarkupGuard, track_output

    history: list[Record] = []
    predictions: list[Record] = []
    for index, turn in enumerate(turns):
        question = turn["content"]
        try:
            with track_output() as stats:
                reply = await asyncio.wait_for(
                    coordinator.process(question=question, session_id=session_id),
                    timeout,
                )
            if stats.retries > stats.recovered:
                raise InvalidReply("tool_repair")
            answer = ToolMarkupGuard().complete(checked_answer(reply))
            if not answer:
                raise InvalidReply("tool_markup")
        except Exception as exc:
            failure: Record = {"error": type(exc).__name__}
            if isinstance(exc, InvalidReply) and str(exc) in _GENERATION_DETAILS:
                failure["reason"] = str(exc)
            elif isinstance(exc, TimeoutError):
                failure["reason"] = "timeout"
            if stats.retries:
                failure.update(
                    tool_text_retries=stats.retries, tool_text_recovered=stats.recovered
                )
            predictions.append(failure)
            # 失去上游历史后不能让后续问答冒充有完整上下文的成功样本。
            predictions.extend({"error": "UpstreamFailure"} for _ in turns[index + 1 :])
            break
        row: Record = {"answer": answer}
        if stats.retries:
            row.update(
                tool_text_retries=stats.retries, tool_text_recovered=stats.recovered
            )
        if annotated(index, turn):
            kw = _check_keywords(answer, turn.get("expect_context_keywords", []))
            if not _use_keywords(turn, answer, kw) or _audit(
                case_id, index, audit_percent
            ):
                try:
                    row["judge"] = await asyncio.wait_for(
                        _llm_judge_context(
                            judge or coordinator.llm_client,
                            history,
                            question,
                            answer,
                            _checks(turn),
                        ),
                        timeout,
                    )
                except Exception as exc:
                    row["judge_error"] = type(exc).__name__
        # 当前问答不能出现在本轮 Judge 的“前文”里。
        predictions.append(row)
        history.append({"question": question, "answer": answer})
    return predictions


async def collect_multiturn(
    cases: list[Record],
    coordinator: Any,
    *,
    judge: Any = None,
    concurrency: int = 1,
    timeout: float = 180,
    audit_percent: int = 20,
    progress: Callable[[int, int], None] | None = None,
) -> Record:
    if not 0 <= audit_percent <= 100:
        raise ValueError("抽检比例无效")

    async def one(case: Record) -> list[Record]:
        return await _run_multiturn_case(
            coordinator,
            case["id"],
            case["turns"],
            make_session_id("multiturn"),
            judge=judge,
            audit_percent=audit_percent,
            timeout=timeout,
        )

    return await collect_cases(
        validate_cases("multiturn", cases), one, concurrency, progress
    )


def _score_case(case: Record, answers: Any, audit_percent: int) -> Record:
    if not isinstance(answers, list) or len(answers) != len(case["turns"]):
        raise ValueError("多轮预测长度与题集不符")
    turns: list[Record] = []
    broken = False
    for index, (turn, row) in enumerate(zip(case["turns"], answers)):
        if not isinstance(row, dict) or (broken and not row.get("error")):
            raise ValueError("多轮上下文不完整")
        scored = annotated(index, turn)
        mark: Record = {
            "turn_index": index,
            "scored": scored,
            "passed": None,
            "method": "skip",
        }
        turns.append(mark)
        if "tool_text_retries" in row:
            retries, recovered = (
                row["tool_text_retries"],
                row.get("tool_text_recovered"),
            )
            if (
                type(retries) is not int
                or type(recovered) is not int
                or not 0 <= recovered <= retries
                or (retries != recovered and not row.get("error"))
            ):
                raise ValueError("工具格式修复记录无效")
            mark.update(tool_text_retries=retries, tool_text_recovered=recovered)
        if row.get("error"):
            broken = True
            mark.update(
                method="error",
                passed=False if scored else None,
                error="generation_error",
            )
            reason = row.get("reason")
            if row["error"] == "UpstreamFailure":
                reason = "upstream"
            elif row["error"] == "TimeoutError":
                reason = "timeout"
            if isinstance(reason, str) and reason in _GENERATION_DETAILS:
                mark["error_detail"] = _GENERATION_DETAILS[reason]
            continue
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("缺少回答或失败标记")
        if not scored:
            continue
        check = _check_keywords(answer, turn.get("expect_context_keywords", []))
        fast = _use_keywords(turn, answer, check)
        mark.update(
            method="keywords" if fast else "judge", keyword_check=check, passed=fast
        )
        if fast and not _audit(case["id"], index, audit_percent):
            continue
        mark["audit"] = fast
        if row.get("judge_error"):
            mark["error"] = "judge_error"
            continue
        result = _parse_judge(row.get("judge"), len(_checks(turn)))
        mark["judge"] = result
        if not fast:
            mark["passed"] = result["error"] == "none"
        # 审计样本只用于估计分歧，不临时改变被测规则。
    return {
        "case_id": case["id"],
        "dimension": case.get("dimension", "其他"),
        "turn_results": turns,
        "total_checks": sum(t["scored"] for t in turns),
        "passed_checks": sum(t["passed"] is True for t in turns),
    }


def score_multiturn(
    cases: list[Record], predictions: Record, audit_percent: int = 20
) -> Record:
    check_predictions(validate_cases("multiturn", cases), predictions)
    details = [
        _score_case(case, predictions[case["id"]], audit_percent) for case in cases
    ]
    turns = [turn for case in details for turn in case["turn_results"]]
    total = sum(row["total_checks"] for row in details)
    passed = sum(row["passed_checks"] for row in details)
    methods = Counter(t["method"] for t in turns)
    errors = sum("error" in t for t in turns)
    audits = [t for t in turns if t.get("audit") and "judge" in t]
    retries = sum(t.get("tool_text_retries", 0) for t in turns)
    recovered = sum(t.get("tool_text_recovered", 0) for t in turns)
    failures = Counter(
        t.get("error") or t["judge"]["error"] for t in turns if t["passed"] is False
    )
    by_dimension: Record = {}
    for case in details:
        counts = by_dimension.setdefault(case["dimension"], {"passed": 0, "total": 0})
        counts["passed"] += case["passed_checks"]
        counts["total"] += case["total_checks"]
    accuracy = passed / total
    return {
        "metric": "multiturn_context_accuracy",
        "total_cases": len(cases),
        "total_turns": len(turns),
        "total_checks": total,
        "passed_checks": passed,
        "score": accuracy,
        "accuracy": accuracy,
        "errors": errors,
        "keyword_passes": methods["keywords"],
        "judge_required": methods["judge"],
        "judge_calls": sum("audit" in t for t in turns),
        "judge_errors": sum(t.get("error") == "judge_error" for t in turns),
        **(
            {"tool_text_retries": retries, "tool_text_recovered": recovered}
            if retries
            else {}
        ),
        "audited": len(audits),
        "disagreements": sum(t["judge"]["error"] != "none" for t in audits),
        "failures": dict(failures),
        "by_dimension": by_dimension,
        "skipped": len(turns) - total,
        **metric_status("multiturn", accuracy, errors),
        "details": details,
    }


async def run_multiturn_eval(coordinator: Any = None) -> Record:
    if coordinator is None:
        with isolated_coordinator() as isolated:
            return await run_multiturn_eval(isolated)
    cases = load_cases("multiturn")
    return score_multiturn(cases, await collect_multiturn(cases, coordinator))
