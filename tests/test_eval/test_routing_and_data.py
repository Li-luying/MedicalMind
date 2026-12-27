import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.eval.datasets import annotated, fingerprint, load_cases, validate_cases
from mediZJ.eval.evaluators.routing_eval import (
    _run_single_routing,
    _vote_routing,
    collect_routing,
    score_routing,
)
from mediZJ.eval.helpers import collect_cases
from mediZJ.lgraph import decompose_rules


def sample(key="q"):
    return {
        "id": key,
        "question": "示例",
        "expected_mode": "swarm",
        "expected_agents": ["b", "a"],
    }


GOOD = {"mode": "swarm", "agents": ["a", "b"], "source": "llm"}
SINGLE = {"mode": "single_agent", "agents": ["a"], "source": "rule"}
INVALID = {"error": "InvalidAssessment", "source": "llm"}


def test_strict_joint_vote_accounts_for_abstentions_and_stability():
    cases = [sample(), sample("r"), sample("s")]
    actual = {
        "q": [SINGLE, GOOD, {**GOOD, "agents": ["b", "a", "a"]}],
        "r": [GOOD, INVALID, INVALID],
        "s": [GOOD] * 3,
    }
    result = score_routing(cases, actual)
    assert result["score"] == pytest.approx(2 / 3)
    assert result["pass_all"] == result["consistency"] == pytest.approx(1 / 3)
    assert result["no_majority"] == 1 and result["disagreements"] == 1
    assert result["errors"] == 2 and result["sources"] == {"rule": 1, "llm": 8}
    assert result["details"][1]["invalid_attempts"] == [2, 3]
    assert result["details"][0]["comparison"]["actual_agents"] == ["a", "b"]
    assert not _vote_routing([GOOD, SINGLE])["majority"]
    assert not _vote_routing([GOOD, SINGLE, {"mode": "swarm", "agents": ["a"]}])[
        "majority"
    ]
    assert not _vote_routing([INVALID, INVALID, INVALID])["majority"]


@pytest.mark.parametrize(
    "vote,reason",
    [
        (SINGLE, "mode"),
        ({**GOOD, "agents": ["c"]}, "wrong_agent"),
        ({**GOOD, "agents": ["a"]}, "missing_agent"),
        ({**GOOD, "agents": ["a", "b", "c"]}, "extra_agent"),
    ],
)
def test_error_attribution(vote, reason):
    result = score_routing([sample()], {"q": [vote] * 3})
    assert result["score"] == 0 and result["consistency"] == 1
    assert result["failures"] == {reason: 1}


@pytest.mark.parametrize(
    "attempts",
    [
        [],
        [False],
        [{"mode": "chat", "agents": ["a"]}],
        [{**SINGLE, "agents": ["a", "b"]}],
    ],
)
def test_invalid_votes(attempts):
    with pytest.raises(ValueError):
        _vote_routing(attempts)


async def test_real_rule_path_and_model_fallback(monkeypatch):
    def fixed(state):
        assert state["intent"] == "medical"
        assert state["recent_history"] == [{"role": "user", "content": "before"}]
        assert "expected_agents" not in state
        return [{"assigned_agent": "a"}]

    monkeypatch.setattr(decompose_rules, "try_rule_decompose", fixed)
    coord = Mock()
    assert (
        await _run_single_routing(
            coord, "示例", {"recent_history": [{"role": "user", "content": "before"}]}
        )
        == SINGLE
    )
    coord.lead_agent.assess_and_decompose.assert_not_called()
    monkeypatch.setattr(decompose_rules, "try_rule_decompose", lambda _: None)
    coord.lead_agent.assess_and_decompose = AsyncMock(
        side_effect=[
            {"_schema_violation": True},
            {"subtasks": []},
            {"subtasks": [{}]},
            TimeoutError("private"),
            {"subtasks": [{"assigned_agent": "b"}, {"assigned_agent": "a"}]},
        ]
    )
    rows = await collect_routing([sample()], coord, runs=5)
    assert [d["error"] for d in rows["q"][:-1]] == [
        "InvalidAssessment",
        "NoSubtasks",
        "MissingAgent",
        "TimeoutError",
    ]
    assert rows["q"][-1] == GOOD
    assert "private" not in str(rows)
    with pytest.raises(ValueError):
        await collect_routing([sample()], coord, runs=0)
    with pytest.raises(ValueError):
        score_routing([sample()], rows, runs=3)
    with pytest.raises(ValueError):
        score_routing([sample()], {})


async def test_parallel_limit_order_and_cancellation():
    active = peak = 0

    async def collect(case):
        nonlocal active, peak
        active += 1
        try:
            peak = max(peak, active)
            await asyncio.sleep(0)
            if case["id"] == "fail":
                raise RuntimeError
            return case["id"]
        finally:
            active -= 1

    data = [sample(str(x)) for x in range(5)]
    progress = []
    result = await collect_cases(data, collect, 2, lambda *args: progress.append(args))
    assert (
        list(result) == ["0", "1", "2", "3", "4"]
        and peak == 2
        and progress[-1] == (5, 5)
    )
    with pytest.raises(RuntimeError):
        await collect_cases([sample("fail"), *data], collect, 2)
    assert active == 0
    with pytest.raises(ValueError):
        await collect_cases(data, collect, 0)


def test_real_datasets_and_invalid_labels():
    assert [len(load_cases(n)) for n in ("routing", "retrieval", "multiturn")] == [
        100,
        100,
        50,
    ]
    turns = [(i, t) for c in load_cases("multiturn") for i, t in enumerate(c["turns"])]
    assert len(turns) == 164 and sum(annotated(i, t) for i, t in turns) == 114
    assert fingerprint({"b": 1, "c": 2}) == fingerprint({"c": 2, "b": 1})
    for name, rows in [
        ("routing", [sample(), sample()]),
        ("unknown", []),
        ("routing", [sample("../")]),
        ("routing", [{**sample(), "expected_mode": "single_agent"}]),
        ("retrieval", [{"id": "r", "query": "q", "expected_doc_ids": []}]),
        (
            "multiturn",
            [{"id": "q", "turns": [{"content": "q", "annotation": "无追问"}]}],
        ),
        (
            "multiturn",
            [
                {
                    "id": "q",
                    "turns": [
                        {"content": "一"},
                        {
                            "content": "二",
                            "annotation": "x",
                            "expect_refers_to": "turn_1",
                        },
                    ],
                }
            ],
        ),
    ]:
        with pytest.raises(ValueError):
            validate_cases(name, rows)
    with pytest.raises(ValueError):
        load_cases("retrieval", limit=0)


async def test_retries_are_auditable_and_never_add_votes(monkeypatch):
    from mediZJ.eval.report import _routing

    monkeypatch.setattr(decompose_rules, "try_rule_decompose", lambda _: None)
    coord = Mock()
    ok = {"subtasks": [{"assigned_agent": "a"}, {"assigned_agent": "b"}]}
    coord.lead_agent.assess_and_decompose = AsyncMock(
        side_effect=[
            {**ok, "_format_retry": True},
            ok,
            {"_format_retry": True, "_parse_error": True},
        ]
    )
    raw = await collect_routing([sample()], coord, runs=3)
    assert coord.lead_agent.assess_and_decompose.await_count == 3
    score = score_routing([sample()], raw)
    assert score["format_retries"] == {"q": [1, 3]}
    assert score["format_recovered"] == 1
    assert score["details"][0]["invalid_attempts"] == [3]
    assert score["errors"] == 1 and score["score"] == 1.0 and not score["pass"]
    assert score["pass_all"] == 0
    assert "q 第1、3票" in "\n".join(_routing(score))
    wrong = score_routing(
        [sample()], {"q": [{**SINGLE, "format_retry": True}, SINGLE, GOOD]}
    )
    assert wrong["score"] == 0
    assert "format_retries" not in score_routing([sample()], {"q": [GOOD] * 3})
