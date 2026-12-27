"""Malformed provider output must never become a visible message or a tool."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mediZJ.core.llm_client import LLMClient
from mediZJ.core.tool_markup import ToolMarkupGuard
from tests.conftest import make_mock_openai_response, make_openai_chunk

FRAGMENT = (
    '< calls>\n< invokes name="search_knowledge">\n< parameter name="query">discard'
)


@pytest.mark.parametrize(
    "fragment",
    [
        FRAGMENT,
        "< calls>\n< invoke name='demo'>",
        '<invoke name="demo">discard</invoke>fake result',
        "< ｜DSML｜function_calls>discard",
        '<|DSML|invoke name="x">discard',
        "<FUNCTION_CALLS>discard",
        "</ tool_calls>discard",
        "< result>discard",
        "<  PARAMETER name='secret'>discard",
        "<invoke",
        "< parameters",
        "<" + " " * 1024 + "calls>",
    ],
)
def test_guard_fails_closed_at_every_split(fragment):
    data = "开头<5。" + fragment
    assert LLMClient._sanitize_content(data) is None
    for index in range(len(data) + 1):
        guard = ToolMarkupGuard()
        sent = guard.feed(data[:index]) + guard.feed(data[index:]) + guard.finish()
        assert sent == "开头<5。" and guard.blocked
        assert guard.feed("discard") == ""


@pytest.mark.parametrize(
    "message",
    [
        "<!--final-->答案",
        "A < B，1 < 3，<18 岁",
        "x < 0.7",
        "<br/>换行",
        "<invoker>正文</invoker>",
        "左括号<",
        "比较 i < calls.length",
    ],
)
def test_normal_content_preserved_without_waiting_for_a_closing_tag(message):
    g = ToolMarkupGuard()
    assert "".join(g.feed(c) for c in message) + g.finish() == message
    assert not g.blocked
    assert LLMClient._sanitize_content(message) == message


def test_plain_text_arrives_without_buffering():
    g = ToolMarkupGuard()
    assert g.feed("正常 < 10，下一句") == "正常 < 10，下一句"
    assert not g.feed("<inv")
    assert g.feed("oice>") == "<invoice>"
    assert g.finish() == ""


async def chunks(message, *, native=False):
    for char in message:
        yield make_openai_chunk(content=char)
    if native:
        yield make_openai_chunk(
            tool_call_delta=[
                SimpleNamespace(
                    index=0,
                    id="id",
                    function=SimpleNamespace(name="real", arguments='{"a":1}'),
                )
            ],
        )
    yield make_openai_chunk(finish_reason="stop", usage={"total_tokens": 10})


@pytest.mark.parametrize("stream", [True, False])
async def test_malformed_tool_response_retries_once_without_tools_or_bad_input(
    mock_llm_client, stream
):
    messages = [{"role": "user", "content": "hi"}]
    first = (
        chunks(FRAGMENT)
        if stream
        else make_mock_openai_response(FRAGMENT, usage={"total_tokens": 10})
    )
    create = AsyncMock(
        side_effect=[
            first,
            make_mock_openai_response("重新回答", usage={"total_tokens": 2}),
        ]
    )
    mock_llm_client.client.chat.completions.create = create
    params = dict(
        messages=messages,
        tools=[{"type": "function"}],
        tool_choice="required",
        parallel_tool_calls=True,
    )
    if stream:
        visible = []
        out = await mock_llm_client.chat_with_tools_stream(
            **params, on_content_token=visible.append
        )
        assert visible == ["重新回答"]
    else:
        out = await mock_llm_client.chat_with_tools(**params)
    assert out.content == "重新回答" and not out.tool_calls
    assert out.usage["total_tokens"] == 12
    assert len(messages) == 1
    assert create.await_count == 2
    redo = create.await_args.kwargs
    assert not (
        {"tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options"}
        & redo.keys()
    )
    assert redo["messages"][:-1] == messages and "discard" not in str(redo)


@pytest.mark.parametrize("stream", [True, False])
async def test_only_native_tool_calls_survive(mock_llm_client, stream):
    item = {"id": "id", "name": "real", "arguments": {"a": 1}}
    raw = (
        chunks(FRAGMENT, native=True)
        if stream
        else make_mock_openai_response(content=FRAGMENT, tool_calls=[item])
    )
    create = AsyncMock(return_value=raw)
    mock_llm_client.client.chat.completions.create = create
    if stream:
        visible = []
        result = await mock_llm_client.chat_with_tools_stream(
            [], on_content_token=visible.append
        )
        assert not visible
    else:
        result = await mock_llm_client.chat_with_tools([])
    assert create.await_count == 1
    assert result.content is None
    assert len(result.tool_calls) == 1 and vars(result.tool_calls[0]) == item


async def test_no_regeneration_after_visible_content(mock_llm_client):
    create = AsyncMock(return_value=chunks("部分正文" + FRAGMENT))
    mock_llm_client.client.chat.completions.create = create
    tokens = []
    with pytest.raises(ValueError, match="正文中混入"):
        await mock_llm_client.chat_with_tools_stream([], on_content_token=tokens.append)
    assert "".join(tokens) == "部分正文" and create.await_count == 1


async def test_repeated_bad_tool_output_fails_without_retry_loop(mock_llm_client):
    create = AsyncMock(return_value=make_mock_openai_response(FRAGMENT))
    mock_llm_client.client.chat.completions.create = create
    with pytest.raises(ValueError, match="有效正文"):
        await mock_llm_client.chat_with_tools_retry([])
    assert create.await_count == 2


async def test_structured_output_does_not_fall_back_to_free_text(mock_llm_client):
    create = AsyncMock(return_value=make_mock_openai_response(FRAGMENT))
    mock_llm_client.client.chat.completions.create = create
    output = await mock_llm_client.chat([], response_format={"type": "json_object"})
    assert output == "" and create.await_count == 1


async def test_reasoning_channel_never_forwards_tool_arguments():
    async def tokens():
        yield make_openai_chunk(content="答", reasoning_content="进度< in")
        yield make_openai_chunk(content="案", reasoning_content="voke name='x'>discard")

    sent = []
    result = await LLMClient._consume_stream(tokens(), on_reasoning_token=sent.append)
    assert result.content == "答案"
    assert result.reasoning_content == "".join(sent) == "进度"
