import json
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.eval.evaluators.multiturn_eval import (
    _audit,
    _check_keywords,
    _parse_judge,
    _use_keywords,
    collect_multiturn,
    score_multiturn,
)
from mediZJ.eval.helpers import EvaluationCoordinator


ASK = {"content": "我给甲预约了明天下午两点。"}
FAST = {
    "content": "我刚才说约的是哪天？",
    "expect_context_keywords": ["明天", "下午两点"],
}
STATE = {
    "content": "改成周一了，现在呢？",
    "context_checks": ["采用新时间", "关联上轮人物"],
    "require_judge": True,
}
OK = {"met": [True, True], "consistent": True, "relevant": True, "error": "none"}
BAD = {
    "met": [False, True],
    "consistent": False,
    "relevant": True,
    "error": "stale_state",
}
REPLY = "你说给甲安排的时间是明天下午两点。"


def group(*turns):
    return {
        "id": "g",
        "dimension": "状态更新",
        "turns": [ASK, *(turns or [FAST, STATE])],
    }


def test_rules_are_conservative():
    assert _use_keywords(
        FAST, REPLY, _check_keywords(REPLY, FAST["expect_context_keywords"])
    )
    for msg in (
        "不是明天下午两点，可能要找其他时间。",
        "明天下午两点",
        "你刚刚说的是明天，我没听清楚。",
    ):
        assert not _use_keywords(
            FAST, msg, _check_keywords(msg, FAST["expect_context_keywords"])
        )
    assert not _use_keywords(STATE, REPLY, _check_keywords(REPLY, ["明天"]))
    assert not _use_keywords(
        {"content": REPLY, "expect_context_keywords": ["明天"]},
        REPLY,
        _check_keywords(REPLY, ["明天"]),
    )
    assert _check_keywords("１ ２ 分", ["12", "12"])["hit"]
    assert not _check_keywords("昨日112人", ["12"])["hit"]
    assert not _check_keywords("", [])["hit"]
    assert _audit("g", 1, 100) and not _audit("g", 1, 0)


@pytest.mark.parametrize(
    "row",
    [
        None,
        {},
        {**OK, "met": [1, 1]},
        {**OK, "met": [True]},
        {**BAD, "error": "none"},
        {**OK, "consistent": "true"},
        {**OK, "error": "wrong_subject"},
    ],
)
def test_invalid_judge_outputs_are_not_truthy(row):
    with pytest.raises(ValueError):
        _parse_judge(row, 2)


async def test_sequence_excludes_current_turn_and_target_from_model_input():
    coord = Mock()
    coord.process = AsyncMock(
        side_effect=[
            {"answer": "我记住了"},
            {"answer": REPLY},
            {"answer": "改为周一了，还是给甲预约。"},
        ]
    )
    judge = Mock(chat=AsyncMock(return_value=json.dumps(OK)))
    pred = await collect_multiturn([group()], coord, judge=judge, audit_percent=0)
    assert [i.kwargs["question"] for i in coord.process.call_args_list] == [
        ASK["content"],
        FAST["content"],
        STATE["content"],
    ]
    assert len({i.kwargs["session_id"] for i in coord.process.call_args_list}) == 1
    judge.chat.assert_awaited_once()
    payload = json.loads(judge.chat.call_args.args[0][1]["content"])
    assert [msg["question"] for msg in payload["history"]] == [
        ASK["content"],
        FAST["content"],
    ]
    assert (
        payload["question"] == STATE["content"]
        and payload["checks"] == STATE["context_checks"]
    )
    result = score_multiturn([group()], pred, audit_percent=0)
    assert result["total_turns"] == 3 and result["passed_checks"] == 2
    assert result["skipped"] == result["keyword_passes"] == result["judge_calls"] == 1
    assert "给甲" not in str(result)


async def test_audit_disagreement_is_visible_and_does_not_override_rule():
    coord = Mock(
        process=AsyncMock(
            side_effect=[{"answer": "好的"}, {"answer": REPLY}, {"answer": "仍然不变"}]
        )
    )
    judge = Mock(
        chat=AsyncMock(
            side_effect=[json.dumps({**BAD, "met": [False]}), json.dumps(BAD)]
        )
    )
    pred = await collect_multiturn([group()], coord, judge=judge, audit_percent=100)
    result = score_multiturn([group()], pred, audit_percent=100)
    assert result["audited"] == result["disagreements"] == 1
    assert result["score"] == 0.5 and result["failures"] == {"stale_state": 1}
    assert result["by_dimension"]["状态更新"] == {"total": 2, "passed": 1}


async def test_invalid_response_and_broken_history_count_as_failures():
    coord = Mock(
        process=AsyncMock(side_effect=[{"answer": "好的"}, {"answer": "含糊不清"}])
    )
    judge = Mock(chat=AsyncMock(return_value="【格式错误】"))
    pred = await collect_multiturn([group(STATE)], coord, judge=judge)
    result = score_multiturn([group(STATE)], pred)
    assert result["judge_errors"] == 1 and result["score"] == 0
    coord.process = AsyncMock(return_value={"answer": "占位", "timeout_occurred": True})
    rows = await collect_multiturn([group()], coord, judge=judge)
    coord.process.assert_awaited_once()
    assert [p["error"] for p in rows["g"]] == [
        "InvalidReply",
        "UpstreamFailure",
        "UpstreamFailure",
    ]
    result = score_multiturn([group()], rows)
    assert (
        result["score"] == 0 and result["total_checks"] == 2 and result["errors"] == 3
    )
    background, followup, _ = result["details"][0]["turn_results"]
    assert background["error_detail"] == "回答超时"
    assert followup["error_detail"] == "前一轮生成失败，本轮未执行"
    for broken in (
        [],
        [{"error": "upstream"}, {"answer": "无历史"}, {"answer": "无历史"}],
        [{}, {}, {}],
    ):
        with pytest.raises(ValueError):
            score_multiturn([group()], {"g": broken})
    with pytest.raises(ValueError):
        await collect_multiturn([group()], coord, audit_percent=-1)


@pytest.mark.parametrize(
    ("response", "detail"),
    [
        ({"answer": "  "}, "回复正文为空"),
        ({"error": "PRIVATE_MESSAGE"}, "问答流程返回错误"),
        ({"answer": "<invoke>PRIVATE_TOOL"}, "回复含工具标记，已拦截"),
        (TimeoutError("PRIVATE_TIMEOUT"), "回答超时"),
        (RuntimeError("PRIVATE_UNKNOWN"), None),
    ],
)
async def test_failed_generation_keeps_only_safe_diagnostics(response, detail):
    coord = Mock(process=AsyncMock(side_effect=[{"answer": "好的"}, response]))
    cases = [group(FAST)]
    pred = await collect_multiturn(cases, coord)
    result = score_multiturn(cases, pred)
    turn = result["details"][0]["turn_results"][1]
    assert turn["error"] == "generation_error" and turn["passed"] is False
    assert turn.get("error_detail") == detail
    assert result["judge_errors"] == 0 and result["errors"] == 1
    assert "PRIVATE_" not in str((result, pred))
    pred["g"][1]["reason"] = "PRIVATE_UNTRUSTED"
    assert "PRIVATE_" not in str(score_multiturn(cases, pred))


async def test_each_conversation_uses_temporary_history_and_no_persistent_identity(
    monkeypatch,
):
    from mediZJ.swarm import lead_agent, swarm_coordinator

    monkeypatch.setattr(lead_agent, "LeadAgent", Mock())
    coordinator = Mock()
    coordinator.process = AsyncMock(
        side_effect=[
            {"answer": "答一"},
            {"answer": "答二"},
            {"answer": "其他人"},
            {"answer": ""},
        ]
    )
    create = Mock(return_value=coordinator)
    monkeypatch.setattr(swarm_coordinator, "SwarmCoordinator", create)
    engine = EvaluationCoordinator(Mock())
    for question, key in (("问一", "a"), ("问二", "a"), ("问三", "b")):
        await engine.process(question, key)
    assert [call.kwargs["temporary_history"] for call in create.call_args_list] == [
        (),
        ({"role": "user", "content": "问一"}, {"role": "assistant", "content": "答一"}),
        (),
    ]
    assert all(c.kwargs["defer_medical"] for c in create.call_args_list)
    assert coordinator.lead_agent.channel_instructions == ""
    with pytest.raises(RuntimeError):
        await engine.process("空", "empty")
    engine.clear()
    assert not engine._history


@pytest.mark.parametrize("recovered", [True, False])
async def test_background_turn_recovery_is_counted_and_does_not_inflate_score(
    recovered,
):
    from mediZJ.core.tool_markup import output_stats
    from mediZJ.eval.report import _multiturn

    async def respond(*, question, session_id):
        stats = output_stats.get()
        assert stats and stats.retries == 0
        if question == ASK["content"]:
            stats.retries += 1
            stats.recovered += int(recovered)
        return {"answer": REPLY}

    pred = await collect_multiturn(
        [group(FAST)], Mock(process=respond), audit_percent=0
    )
    assert output_stats.get() is None
    result = score_multiturn([group(FAST)], pred, audit_percent=0)
    assert result["tool_text_retries"] == 1
    assert result["tool_text_recovered"] == int(recovered)
    assert result["score"] == float(recovered)
    assert "非结构化工具输出" in "\n".join(_multiturn(result))
    pred["g"][0]["tool_text_recovered"] = 2
    with pytest.raises(ValueError, match="记录无效"):
        score_multiturn([group(FAST)], pred, audit_percent=0)


async def test_tool_text_matching_keywords_is_never_an_answer():
    coord = Mock(
        process=AsyncMock(
            side_effect=[
                {"answer": "好的"},
                {"answer": "< calls>< invoke name='x'>" + REPLY},
            ]
        )
    )
    pred = await collect_multiturn([group(FAST)], coord, audit_percent=0)
    assert "answer" not in pred["g"][1]
    result = score_multiturn([group(FAST)], pred, audit_percent=0)
    assert result["score"] == 0 and result["errors"] == 1
