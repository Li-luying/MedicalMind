"""以 (执行模式, Agent 集合) 为一张票。失败不投票但保留分母。"""

import asyncio
from collections import Counter
from collections.abc import Callable
from statistics import fmean
from typing import Any

from ..config import ROUTING_RUNS, THRESHOLDS
from ..datasets import (
    Record,
    check_predictions,
    load_cases,
    string_list,
    validate_cases,
)
from ..helpers import collect_cases, isolated_coordinator


async def _run_single_routing(
    coordinator: Any, question: str, context: Record | None = None
) -> Record:
    """与 SupervisorGraph 的医疗分解节点保持一致，不执行后面的专科 Worker。"""
    from mediZJ.lgraph.decompose_rules import try_rule_decompose

    context = context or {}
    tasks = try_rule_decompose(
        {
            "question": question,
            "intent": "medical",
            "context": context,
            "recent_history": context.get("recent_history", []),
            "clarify_rounds": context.get("clarify_rounds", 0),
        }
    )
    source = "rule"
    retry = {}
    if tasks is None:
        source = "llm"
        assessment = await coordinator.lead_agent.assess_and_decompose(
            question, context=context
        )
        if assessment.get("_format_retry") is True:
            retry["format_retry"] = True
        if assessment.get("_parse_error") or assessment.get("_schema_violation"):
            return {"error": "InvalidAssessment", "source": source, **retry}
        tasks = assessment.get("subtasks")
    if not isinstance(tasks, list) or not tasks:
        return {"error": "NoSubtasks", "source": source}
    agents = [
        task.get("assigned_agent") if isinstance(task, dict) else None for task in tasks
    ]
    if not string_list(agents):
        return {"error": "MissingAgent", "source": source}
    return {
        "mode": "single_agent" if len(tasks) == 1 else "swarm",
        "agents": sorted(set(agents)),
        "source": source,
        **retry,
    }


def _vote_routing(results: list[Record]) -> Record:
    if not results:
        raise ValueError("路由至少需要一次预测")
    votes: Counter[tuple[str, tuple[str, ...]]] = Counter()
    for attempt in results:
        if not isinstance(attempt, dict):
            raise ValueError("路由预测格式无效")
        mode, agents = attempt.get("mode"), attempt.get("agents")
        if attempt.get("error") or mode == "error":
            continue
        if mode not in ("single_agent", "swarm") or not string_list(agents):
            raise ValueError("无效的路由模式或 Agent")
        unique = tuple(sorted(set(agents)))
        if mode == "single_agent" and len(unique) != 1:
            raise ValueError("单 Agent 路由需要恰好一个 Agent")
        votes[(mode, unique)] += 1
    count = max(votes.values(), default=0)
    majority = count * 2 > len(results)
    if majority:
        (mode, selected), _ = votes.most_common(1)[0]
    else:
        mode, selected = "no_majority", ()
    return {
        "mode": mode,
        "agents": list(selected),
        "majority": majority,
        "vote_count": count,
        "total_runs": len(results),
        "failed_runs": len(results) - sum(votes.values()),
        "distinct_votes": len(votes),
    }


def _compare_routing(expected: Record, actual: Record) -> Record:
    mode_match = expected["expected_mode"] == actual["mode"]
    gold, selected = set(expected["expected_agents"]), set(actual["agents"])
    overlap = len(gold & selected)
    return {
        "mode_match": mode_match,
        "agent_exact_match": mode_match and gold == selected,
        "agent_set_match": gold == selected,
        "agent_recall": overlap / len(gold) if gold else 0.0,
        "agent_precision": overlap / len(selected) if selected else 0.0,
        "expected_mode": expected["expected_mode"],
        "actual_mode": actual["mode"],
        "expected_agents": sorted(gold),
        "actual_agents": sorted(selected),
        "missing_agents": sorted(gold - selected),
        "extra_agents": sorted(selected - gold),
    }


async def collect_routing(
    cases: list[Record],
    coordinator: Any,
    *,
    runs: int = ROUTING_RUNS,
    concurrency: int = 1,
    timeout: float = 120,
    progress: Callable[[int, int], None] | None = None,
) -> Record:
    if runs < 1:
        raise ValueError("投票次数必须为正数")

    async def collect(case: Record) -> list[Record]:
        attempts = []
        for _ in range(runs):
            try:
                result = await asyncio.wait_for(
                    _run_single_routing(
                        coordinator, case["question"], case.get("context")
                    ),
                    timeout,
                )
            except Exception as exc:
                result = {"error": type(exc).__name__, "source": "llm"}
            attempts.append(result)
        return attempts

    return await collect_cases(
        validate_cases("routing", cases), collect, concurrency, progress
    )


def score_routing(
    cases: list[Record], predictions: Record, runs: int = ROUTING_RUNS
) -> Record:
    check_predictions(validate_cases("routing", cases), predictions)
    details = []
    sources: Counter[str] = Counter()
    retried: dict[str, list[int]] = {}
    recovered = 0
    first_correct = 0
    for case in cases:
        attempts = predictions[case["id"]]
        if not isinstance(attempts, list) or len(attempts) != runs:
            raise ValueError(f"{case['id']} 的投票次数不匹配")
        voted = _vote_routing(attempts)
        for index, attempt in enumerate(attempts, 1):
            if attempt.get("format_retry") is True:
                retried.setdefault(case["id"], []).append(index)
                recovered += int(
                    not attempt.get("error") and attempt.get("mode") != "error"
                )
        sources.update(attempt.get("source", "unknown") for attempt in attempts)
        single = [
            _compare_routing(case, _vote_routing([attempt]))["agent_exact_match"]
            for attempt in attempts
        ]
        first = single[0]
        first_correct += int(first)
        comparison = _compare_routing(case, voted)
        if not voted["majority"]:
            reason = "no_majority"
        elif comparison["agent_exact_match"]:
            reason = "ok"
        elif not comparison["mode_match"]:
            reason = "mode"
        elif comparison["missing_agents"] and comparison["extra_agents"]:
            reason = "wrong_agent"
        else:
            reason = "missing_agent" if comparison["missing_agents"] else "extra_agent"
        details.append(
            {
                "case_id": case["id"],
                "difficulty": case.get("difficulty", "unknown"),
                "voted_result": voted,
                "comparison": comparison,
                "reason": reason,
                "first_exact_match": first,
                "attempts_correct": sum(single),
                "invalid_attempts": [
                    i
                    for i, attempt in enumerate(attempts, 1)
                    if attempt.get("error") or attempt.get("mode") == "error"
                ],
            }
        )

    total = len(details)
    comparisons = [row["comparison"] for row in details]
    votes = [row["voted_result"] for row in details]
    correct = sum(c["agent_exact_match"] for c in comparisons)
    accuracy = correct / total
    mode_accuracy = sum(c["mode_match"] for c in comparisons) / total
    threshold = THRESHOLDS["routing_accuracy"]
    errors = sum(v["failed_runs"] for v in votes)
    return {
        "metric": "routing_accuracy",
        "total_cases": total,
        "runs": runs,
        "correct": correct,
        "score": accuracy,
        "agent_exact_accuracy": accuracy,
        "first_exact_accuracy": first_correct / total,
        "mode_accuracy": mode_accuracy,
        "vote_gain": (correct - first_correct) / total,
        "pass_all": sum(row["attempts_correct"] == runs for row in details) / total,
        "consistency": sum(v["vote_count"] == runs for v in votes) / total,
        "failures": dict(Counter(r["reason"] for r in details if r["reason"] != "ok")),
        "agent_set_accuracy": sum(c["agent_set_match"] for c in comparisons) / total,
        "agent_precision": fmean(c["agent_precision"] for c in comparisons),
        "agent_recall": fmean(c["agent_recall"] for c in comparisons),
        "no_majority": sum(not v["majority"] for v in votes),
        "disagreements": sum(v["distinct_votes"] > 1 for v in votes),
        "sources": dict(sources),
        **(
            {"format_retries": retried, "format_recovered": recovered}
            if retried
            else {}
        ),
        "errors": errors,
        "threshold": threshold,
        "mode_pass": mode_accuracy >= threshold,
        "agent_pass": accuracy >= threshold,
        "pass": accuracy >= threshold and errors == 0,
        "details": details,
    }


async def run_routing_eval(
    coordinator: Any = None, *, runs: int = ROUTING_RUNS
) -> Record:
    if coordinator is None:
        with isolated_coordinator(with_knowledge=False) as isolated:
            return await run_routing_eval(isolated, runs=runs)
    cases = load_cases("routing")
    return score_routing(
        cases, await collect_routing(cases, coordinator, runs=runs), runs
    )
