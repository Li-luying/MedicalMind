"""路由采用与真实问诊相同的输出结构约束。"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mediZJ.swarm.lead_agent import ROUTING_TEMPERATURE, LeadAgent, _parse_assessment

TASK = {"description": "梳理风险", "assigned_agent": "diagnostic_agent"}
BODY = json.dumps(
    {"subtasks": [TASK], "reason": "需要评估个体风险"}, ensure_ascii=False
)


@pytest.mark.parametrize(
    "template",
    [
        "{}",
        "  \n{}\n",
        "\x60\x60\x60json\n{}\n\x60\x60\x60",
        "\x60\x60\x60\n{}\n\x60\x60\x60",
    ],
)
def test_one_json_object_only(template):
    actual = _parse_assessment(template.format(BODY))
    assert actual["subtasks"] == [{**TASK, "type": "knowledge_search"}]
    assert actual["reason"] == "需要评估个体风险"


@pytest.mark.parametrize(
    "payload",
    [
        BODY + BODY,
        "解释\n" + BODY,
        BODY[:-1],
        BODY + "后缀",
        "",
        "\x60\x60\x60json\n" + BODY,
    ],
)
def test_partial_json_or_extra_material_does_not_receive_credit(payload):
    assert _parse_assessment(payload)["_parse_error"] is True


@pytest.mark.parametrize(
    "tasks",
    [
        None,
        [],
        [{}],
        [TASK, TASK],
        ["bad"],
        [TASK] * 4,
        [{**TASK, "description": " "}],
        [{**TASK, "assigned_agent": ["consultation_agent"]}],
        [{**TASK, "assigned_agent": "consultation_agent|diagnostic_agent"}],
        [{**TASK, "assigned_agent": "unknown"}],
    ],
)
def test_invalid_tasks_use_marked_fallback(tasks):
    actual = _parse_assessment(json.dumps({"subtasks": tasks}))
    assert actual["_schema_violation"] is True
    assert actual["subtasks"][0]["assigned_agent"] == "consultation_agent"


@pytest.mark.parametrize("stream", [True, False])
async def test_decomposition_matches_streamed_and_nonstreamed_calls(stream):
    client = Mock(
        chat=AsyncMock(return_value=BODY),
        chat_with_tools_stream=AsyncMock(return_value=SimpleNamespace(content=BODY)),
    )
    lead = LeadAgent(client)
    if stream:
        lead.set_on_thinking(Mock())
    actual = await lead.assess_and_decompose(
        "接下来要关注什么？",
        context={"recent_history": [{"role": "user", "content": "刚刚有新情况"}]},
    )
    assert actual == _parse_assessment(BODY)
    call = (client.chat_with_tools_stream if stream else client.chat).await_args
    assert call.kwargs["temperature"] == ROUTING_TEMPERATURE == 0.2
    messages = call.kwargs["messages"] if stream else call.args[0]
    assert "不要让" in messages[0]["content"] and "紧急就医" in messages[0]["content"]
    assert "刚刚有新情况" in messages[1]["content"]
    assert "consultation_agent |" not in messages[1]["content"]
    assert "禁止直接确诊" in messages[0]["content"]


async def test_provider_exception_does_not_leak_error_text():
    lead = LeadAgent(Mock(chat=AsyncMock(side_effect=RuntimeError("private"))))
    result = await lead.assess_and_decompose("测试分工")
    assert result["subtasks"] == [] and "private" not in result["reason"]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("repair", [BODY, "{}", RuntimeError("untrusted")])
async def test_only_invalid_assessments_get_one_schema_retry(stream, repair):
    broken = "untrusted text"
    chat = AsyncMock(side_effect=[repair] if stream else [broken, repair])
    client = Mock(
        chat=chat,
        chat_with_tools_stream=AsyncMock(return_value=SimpleNamespace(content=broken)),
    )
    lead = LeadAgent(client)
    if stream:
        lead.set_on_thinking(Mock())
    result = await lead.assess_and_decompose("需要做哪些准备？")
    assert result["_format_retry"] is True
    assert chat.await_count == (1 if stream else 2)
    assert client.chat_with_tools_stream.await_count == int(stream)
    redo = chat.await_args
    assert redo.kwargs["temperature"] == 0.0
    assert redo.kwargs["response_format"] == {"type": "json_object"}
    assert "untrusted" not in str(redo.args) + str(result)
    assert "需要做哪些准备" in redo.args[0][1]["content"]
    if repair == BODY:
        assert result["subtasks"] == _parse_assessment(BODY)["subtasks"]
        assert not result.get("_schema_violation")
    else:
        assert result.get("_schema_violation") or result.get("_parse_error")
        assert result["subtasks"][0]["assigned_agent"] == "consultation_agent"
