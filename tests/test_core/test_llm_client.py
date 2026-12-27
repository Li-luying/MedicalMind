"""test_core/test_llm_client.py — LLMClient 单元测试"""

import pytest
from unittest.mock import AsyncMock

from mediZJ.core.llm_client import LLMClient, LLMResponse, ToolCall
from tests.helpers import make_mock_openai_response


class TestLLMResponse:
    def test_has_tool_calls_true(self):
        resp = LLMResponse(
            content=None,
            tool_calls=[ToolCall(id="1", name="test", arguments={})],
            finish_reason="tool_calls",
        )
        assert resp.has_tool_calls() is True

    def test_has_tool_calls_false(self):
        resp = LLMResponse(content="hello", tool_calls=[], finish_reason="stop")
        assert resp.has_tool_calls() is False

    def test_reasoning_content(self):
        resp = LLMResponse(
            content="answer",
            tool_calls=[],
            finish_reason="stop",
            reasoning_content="Let me think...",
        )
        assert resp.reasoning_content == "Let me think..."

    def test_usage_dict(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        resp = LLMResponse(content="", tool_calls=[], finish_reason="stop", usage=usage)
        assert resp.usage == usage


class TestToolCall:
    def test_tool_call_creation(self):
        tc = ToolCall(id="call_1", name="search", arguments={"q": "test"})
        assert tc.id == "call_1"
        assert tc.name == "search"
        assert tc.arguments == {"q": "test"}


class TestCreateMessage:
    def test_create_message(self, mock_llm_client):
        msg = mock_llm_client.create_message("user", "hello")
        assert msg == {"role": "user", "content": "hello"}

    def test_create_system_message(self, mock_llm_client):
        msg = mock_llm_client.create_message("system", "prompt")
        assert msg == {"role": "system", "content": "prompt"}


class TestCreateToolMessage:
    def test_create_tool_message(self, mock_llm_client):
        msg = mock_llm_client.create_tool_message("tc_1", "search", {"result": "ok"})
        assert msg["role"] == "tool"
        assert msg["tool_call_id"] == "tc_1"
        assert msg["name"] == "search"
        assert "ok" in msg["content"]


class TestParseResponse:
    def test_parse_simple_text_response(self):
        response = make_mock_openai_response(content="hello world")
        result = LLMClient._parse_response(response)
        assert result.content == "hello world"
        assert result.finish_reason == "stop"
        assert result.tool_calls == []

    def test_parse_response_with_tool_calls(self):
        response = make_mock_openai_response(
            content=None,
            finish_reason="tool_calls",
            tool_calls=[
                {"id": "call_1", "name": "search", "arguments": '{"q": "test"}'}
            ],
        )
        result = LLMClient._parse_response(response)
        assert result.has_tool_calls()
        assert result.tool_calls[0].name == "search"
        assert result.tool_calls[0].arguments == {"q": "test"}

    def test_parse_response_with_reasoning(self):
        response = make_mock_openai_response(
            content="answer",
            reasoning_content="thinking...",
        )
        result = LLMClient._parse_response(response)
        assert result.reasoning_content == "thinking..."

    def test_parse_response_with_usage(self):
        response = make_mock_openai_response(
            content="test",
            usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        )
        result = LLMClient._parse_response(response)
        assert result.usage["total_tokens"] == 30


class TestChatWithTools:
    @pytest.mark.asyncio
    async def test_chat_with_tools_returns_llm_response(self, mock_llm_client):
        mock_llm_client.client.chat.completions.create = AsyncMock(
            return_value=make_mock_openai_response(content="test response")
        )
        result = await mock_llm_client.chat_with_tools(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "test_tool"}}],
        )
        assert isinstance(result, LLMResponse)
        assert result.content == "test response"

    @pytest.mark.asyncio
    async def test_chat_with_tools_uses_default_temperature(self, mock_llm_client):
        create_mock = AsyncMock(return_value=make_mock_openai_response(content="ok"))
        mock_llm_client.client.chat.completions.create = create_mock
        mock_llm_client.temperature = 0.5

        await mock_llm_client.chat_with_tools(
            messages=[{"role": "user", "content": "hi"}],
        )
        call_args = create_mock.call_args[1]
        assert call_args["temperature"] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("effort", ["high", "xhigh"])
async def test_zero_temperature_and_effort_survive_retry_wrapper(mock_llm_client, effort):
    create = AsyncMock(return_value=make_mock_openai_response(content="ok"))
    mock_llm_client.client.chat.completions.create = create
    mock_llm_client.reasoning_effort = effort
    result = await mock_llm_client.chat_with_tools_retry(
        [{"role": "user", "content": "test"}], temperature=0, max_retries=0,
    )
    assert result.content == "ok"
    assert create.await_count == 1
    assert create.call_args.kwargs["temperature"] == 0
    assert create.call_args.kwargs["reasoning_effort"] == effort


@pytest.mark.asyncio
async def test_zero_retries_still_makes_one_call(mock_llm_client):
    mock_llm_client.chat = AsyncMock(return_value="ok")
    assert await mock_llm_client.chat_with_retry([], max_retries=0) == "ok"
    mock_llm_client.chat.assert_awaited_once()


@pytest.mark.parametrize("mode", ["complete", "cancel", "callback-error"])
async def test_stream_always_closes_on_exit(mock_llm_client, mode):
    import asyncio

    from tests.conftest import make_openai_chunk

    started = asyncio.Event()

    class Stream:
        close = AsyncMock()

        async def __aiter__(self):
            started.set()
            if mode == "cancel":
                await asyncio.Event().wait()
            yield make_openai_chunk(content="ok", finish_reason="stop")

    stream = Stream()
    mock_llm_client.client.chat.completions.create = AsyncMock(return_value=stream)

    def on_token(token):
        if mode == "callback-error":
            raise ValueError("callback failed")

    task = asyncio.create_task(mock_llm_client._stream_chunks({}, on_token))
    await asyncio.wait_for(started.wait(), timeout=1)
    if mode == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif mode == "callback-error":
        with pytest.raises(ValueError, match="callback failed"):
            await task
    else:
        assert (await task).content == "ok"
    stream.close.assert_awaited_once()


async def test_releasing_model_pool_survives_failed_close_and_can_reopen(monkeypatch):
    from types import SimpleNamespace
    from mediZJ.core import llm_client as llm

    broken = SimpleNamespace(close=AsyncMock(side_effect=OSError()))
    healthy = SimpleNamespace(close=AsyncMock())
    monkeypatch.setattr(llm, "_shared_openai_clients", {"first": broken, "second": healthy})
    monkeypatch.setattr(llm, "_llm_semaphore", None)
    old = llm._get_llm_semaphore()
    await llm.close_shared_llm_clients()
    await llm.close_shared_llm_clients()
    assert not llm._shared_openai_clients
    assert llm._get_llm_semaphore() is not old
    broken.close.assert_awaited_once()
    healthy.close.assert_awaited_once()


async def test_per_request_effort_uses_the_same_pool_without_leaking(mock_llm_client):
    import asyncio

    mock_llm_client.reasoning_effort = "high"
    observed = {}

    async def model(**params):
        await asyncio.sleep(0)
        observed[params["messages"][0]["content"]] = params["reasoning_effort"]
        return make_mock_openai_response(content="ok")

    mock_llm_client.client.chat.completions.create = AsyncMock(side_effect=model)
    levels = ("none", "low", "medium", "high", "xhigh")

    async def request(level):
        scoped = mock_llm_client.with_reasoning_effort(level)
        assert scoped.client is mock_llm_client.client
        await scoped.chat([{"role": "user", "content": level}])

    await asyncio.gather(*(request(level) for level in levels))
    assert observed == {level: level for level in levels}
    assert mock_llm_client.reasoning_effort == "high"
