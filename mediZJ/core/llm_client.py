"""
LLM客户端
支持调用 OpenAI 兼容的 API（如字节跳动豆包、OpenAI、Deepseek 等）
支持 function calling
"""
import os
import asyncio
import json
from copy import copy
from inspect import isawaitable
from typing import List, Dict, Any, Literal, Optional
from dataclasses import dataclass
from openai import AsyncOpenAI
from loguru import logger

from mediZJ.core.prompt_loader import PromptLoader
from mediZJ.core.stream_token_router import strip_final_marker
from mediZJ.core.tool_markup import ToolMarkupGuard, output_stats


ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]


@dataclass
class ToolCall:
    """Function call 数据结构"""
    id: str
    name: str
    arguments: Dict[str, Any]


# 进程级共享的 AsyncOpenAI 客户端：httpx 连接池全进程复用，
# 避免每请求新建连接池导致高并发下连接数膨胀
_shared_openai_clients: Dict[Any, AsyncOpenAI] = {}

# LLM 全局并发上限（保护上游 API 配额），惰性初始化以读取环境变量
_llm_semaphore: Optional[asyncio.Semaphore] = None


def _get_shared_openai_client(api_key: str, base_url: str) -> AsyncOpenAI:
    """获取（或创建）共享的 AsyncOpenAI 客户端"""
    key = (base_url, api_key)
    client = _shared_openai_clients.get(key)
    if client is None or client.is_closed is True:
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(os.getenv("LLM_TIMEOUT", "60")),
            max_retries=2,
        )
        _shared_openai_clients[key] = client
    return client


async def close_shared_llm_clients() -> None:
    """在所有使用模型的后台任务停止后释放连接池及绑定事件循环的限流器。"""
    global _llm_semaphore
    clients = list(_shared_openai_clients.values())
    _shared_openai_clients.clear()
    _llm_semaphore = None
    for client in clients:
        try:
            await client.close()
        except Exception as exc:
            logger.warning("LLM connection cleanup failed ({})", type(exc).__name__)


def _get_llm_semaphore() -> asyncio.Semaphore:
    """获取 LLM 并发限制信号量"""
    global _llm_semaphore
    if _llm_semaphore is None:
        _llm_semaphore = asyncio.Semaphore(
            int(os.getenv("LLM_MAX_CONCURRENCY", "16"))
        )
    return _llm_semaphore


@dataclass
class LLMResponse:
    """LLM 响应数据结构（支持 function calling）"""
    content: Optional[str]
    tool_calls: List[ToolCall]
    finish_reason: str  # "stop", "tool_calls", "length", "content_filter"
    reasoning_content: Optional[str] = None  # 模型原生推理内容（如 GLM-4.7、DeepSeek-R1）
    usage: Optional[Dict[str, int]] = None  # {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}

    malformed_tool_text: bool = False

    def has_tool_calls(self) -> bool:
        """是否包含 function calls"""
        return len(self.tool_calls) > 0


class LLMClient:
    """统一的LLM客户端，支持多种模型"""

    def __init__(
        self, model_type: str = "openai_compatible", *,
        model_name: Optional[str] = None, api_key: Optional[str] = None,
        base_url: Optional[str] = None, temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ):
        """
        初始化LLM客户端

        Args:
            model_type: 模型类型，默认 "openai_compatible"（支持 OpenAI 兼容的 API）
        """
        self.model_type = model_type

        if model_type == "openai_compatible":
            # 使用 OpenAI 兼容的 API（通过 .env 环境变量配置）
            api_key = api_key or os.getenv("LLM_API_KEY")
            base_url = base_url or os.getenv("LLM_BASE_URL")
            if not api_key or not base_url:
                raise ValueError("LLM_API_KEY 或 LLM_BASE_URL 未设置，请在 .env 文件中配置")

            self.client = _get_shared_openai_client(api_key, base_url)
            self.model_name = model_name or os.getenv("LLM_MODEL_NAME") or "gpt-4o"
            self.temperature = temperature if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.7"))
            self.max_tokens = max_tokens if max_tokens is not None else int(os.getenv("LLM_MAX_TOKENS", "8192"))
            # OpenAI-compatible gateways may support disabling or reducing native reasoning.
            self.reasoning_effort = os.getenv("LLM_REASONING_EFFORT", "").strip() or None
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    def with_reasoning_effort(self, level: ReasoningEffort) -> "LLMClient":
        """共享底层 HTTP 连接池，单轮参数不修改默认客户端或进程环境。"""
        scoped = copy(self)
        scoped.reasoning_effort = level
        return scoped

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        *,
        require_complete: bool = False,
        **kwargs
    ) -> str:
        """
        异步聊天接口（纯文本场景，委托 chat_with_tools 并提取 .content）

        走 chat_with_tools(tools=None) 统一链路，自动获得 _sanitize_content()
        XML 清洗，防止模型将 tool-call 格式输出为原始文本泄露到回答中。
        """
        response = await self.chat_with_tools(
            messages=messages,
            tools=None,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
        if require_complete and (
            response.finish_reason != "stop" or response.tool_calls
            or response.malformed_tool_text or not (response.content or "").strip()
        ):
            raise ValueError("incomplete model answer")
        return response.content or ""

    async def chat_with_retry(
        self,
        messages: List[Dict[str, str]],
        max_retries: int = 3,
        **kwargs
    ) -> str:
        """
        带重试的聊天接口

        Args:
            messages: 消息列表
            max_retries: 最大重试次数

        Returns:
            模型返回的文本
        """
        # 保持原有的总尝试次数。关闭重试时仍发送一次请求。
        for attempt in range(max_retries - 1):
            try:
                return await self.chat(messages, **kwargs)
            except Exception as exc:
                logger.warning("Retry {}/{} after {}", attempt + 1, max_retries, type(exc).__name__)
                await asyncio.sleep(2 ** attempt)
        return await self.chat(messages, **kwargs)

    def create_message(self, role: str, content: str) -> Dict[str, str]:
        """
        创建消息对象

        Args:
            role: 角色，"user" 或 "assistant" 或 "system"
            content: 消息内容

        Returns:
            消息字典
        """
        return {"role": role, "content": content}

    @staticmethod
    def _sanitize_content(content: Optional[str]) -> Optional[str]:
        return ToolMarkupGuard().complete(content)

    async def _checked_completion(self, params: Dict[str, Any]) -> LLMResponse:
        response = await self.client.chat.completions.create(**params)
        return await self._recover_tool_text(params, self._parse_response(response))

    async def _recover_tool_text(
        self, params: Dict[str, Any], result: LLMResponse, on_content_token=None
    ) -> LLMResponse:
        """异常工具文本不进历史。未交付正文时仅允许一次无工具重答。"""
        if not result.malformed_tool_text or result.has_tool_calls():
            return result
        if params.get("response_format"):
            # 结构化请求由调用方校验，不要把自然语言答复混入路由或评审。
            result.content = None
            return result
        if on_content_token and strip_final_marker(result.content or "").strip():
            # 部分文字已发给用户，此时重答会拼接两份答案。
            raise ValueError("正文中混入非结构化工具调用")
        logger.warning("检测到非结构化工具调用，重新生成一次正文")
        stats = output_stats.get()
        if stats is not None:
            stats.retries += 1
        clean = {key: value for key, value in params.items() if key not in (
            "tools", "tool_choice", "parallel_tool_calls", "stream", "stream_options",
        )}
        clean["messages"] = [
            *params["messages"],
            {"role": "system", "content": PromptLoader.load("lgraph/repair_tool_output.j2")},
        ]
        # 不递归调用 chat_with_tools，避免信号量重入及重试叠加。
        raw = await self.client.chat.completions.create(**clean)
        answer = self._parse_response(raw)
        if answer.malformed_tool_text or answer.has_tool_calls() or not answer.content:
            raise ValueError("重答没有返回有效正文")
        if stats is not None:
            stats.recovered += 1
        if result.usage:
            usage = answer.usage or {}
            answer.usage = {k: v + usage.get(k, 0) for k, v in result.usage.items()}
        if on_content_token:
            on_content_token(answer.content)
        return answer

    @staticmethod
    def _parse_response(response) -> LLMResponse:
        """解析 OpenAI 响应为 LLMResponse"""
        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        tool_calls = []
        if hasattr(message, 'tool_calls') and message.tool_calls:
            for tc in message.tool_calls:
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments)
                ))

        reasoning_content = getattr(message, 'reasoning_content', None)

        usage = None
        if hasattr(response, 'usage') and response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        guard = ToolMarkupGuard()
        return LLMResponse(
            content=guard.complete(message.content),
            malformed_tool_text=guard.blocked,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            reasoning_content=LLMClient._sanitize_content(reasoning_content),
            usage=usage,
        )

    async def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        带工具支持的聊天接口

        Args:
            messages: 消息列表
            tools: 工具定义列表（OpenAI format）
            tool_choice: 工具选择策略 ("auto"/"required"/"none")
            temperature: 温度参数
            max_tokens: 最大token数

        Returns:
            LLMResponse 对象
        """
        try:
            from mediZJ.trace.context import traced_span
            from mediZJ.trace.models import SpanType, LLMAttributes as LLMAttrs
            trace_available = True
        except ImportError:
            trace_available = False

        try:
            temperature = self.temperature if temperature is None else temperature
            max_tokens = self.max_tokens if max_tokens is None else max_tokens

            logger.debug(f"Calling LLM with {len(tools) if tools else 0} tools")

            # 准备请求参数
            request_params = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **kwargs
            }
            if self.reasoning_effort and "reasoning_effort" not in request_params:
                request_params["reasoning_effort"] = self.reasoning_effort

            # 添加工具参数（如果提供）
            if tools:
                request_params["tools"] = tools
                if tool_choice != "auto":
                    request_params["tool_choice"] = tool_choice

            if trace_available:
                with traced_span(SpanType.LLM, name="chat_with_tools") as span:
                    span.llm_attrs = LLMAttrs(model=self.model_name)
                    async with _get_llm_semaphore():
                        llm_response = await self._checked_completion(request_params)
                    if llm_response.usage:
                        span.llm_attrs.prompt_tokens = llm_response.usage.get("prompt_tokens", 0)
                        span.llm_attrs.completion_tokens = llm_response.usage.get("completion_tokens", 0)
                        span.llm_attrs.total_tokens = llm_response.usage.get("total_tokens", 0)
                    span.llm_attrs.finish_reason = llm_response.finish_reason
                    span.llm_attrs.output_content_summary = llm_response.content or ""
                    return llm_response
            else:
                async with _get_llm_semaphore():
                    return await self._checked_completion(request_params)

        except Exception as e:
            # 上游错误可能回显请求内容或鉴权信息。
            logger.error("LLM call with tools failed ({})", type(e).__name__)
            raise

    async def chat_with_tools_retry(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
        base_delay: float = 1.0,
        **kwargs
    ) -> LLMResponse:
        """带指数退避重试的工具调用

        - HTTP 4xx（除 429）: 不重试
        - HTTP 5xx / 网络错误 / 超时 / 429: 重试
        - 指数退避: base_delay * 2^attempt

        Args:
            max_retries: 最大重试次数（含首次，共 max_retries 次尝试）
            base_delay: 基础退避延迟（秒）
        """
        max_retries = max(1, max_retries)
        for attempt in range(max_retries):
            try:
                return await self.chat_with_tools(
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs
                )
            except Exception as e:
                if not _is_retryable(e):
                    raise
                if attempt == max_retries - 1:
                    logger.error(
                        f"LLM call failed after {max_retries} attempts ({type(e).__name__})"
                    )
                    raise
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"LLM call retry {attempt + 1}/{max_retries - 1} "
                    f"after {delay:.1f}s ({type(e).__name__})"
                )
                await asyncio.sleep(delay)
        raise RuntimeError("LLM 请求未完成")

    async def chat_with_tools_stream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        on_content_token: Optional[Any] = None,
        on_reasoning_token: Optional[Any] = None,
        on_tools_detected: Optional[Any] = None,
        **kwargs
    ) -> LLMResponse:
        """
        流式聊天接口，逐 token 回调

        Args:
            messages: 消息列表
            tools: 工具定义列表
            tool_choice: 工具选择策略
            on_content_token: 内容 token 回调 fn(token: str)
            on_reasoning_token: 推理内容 token 回调 fn(token: str)
            on_tools_detected: 首次检测到 tool_calls 时的回调 fn()

        Returns:
            LLMResponse 对象（与非流式兼容）
        """
        try:
            from mediZJ.trace.context import traced_span
            from mediZJ.trace.models import SpanType, LLMAttributes as LLMAttrs
            trace_available = True
        except ImportError:
            trace_available = False

        try:
            temperature = self.temperature if temperature is None else temperature
            max_tokens = self.max_tokens if max_tokens is None else max_tokens

            request_params = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                **kwargs
            }
            if self.reasoning_effort and "reasoning_effort" not in request_params:
                request_params["reasoning_effort"] = self.reasoning_effort

            if tools:
                request_params["tools"] = tools
                if tool_choice != "auto":
                    request_params["tool_choice"] = tool_choice

            if trace_available:
                async with traced_span(SpanType.LLM, name="chat_with_tools_stream") as span:
                    span.llm_attrs = LLMAttrs(model=self.model_name)
                    # 流式期间持续持有信号量（一条流占用一个上游连接）
                    async with _get_llm_semaphore():
                        result = await self._stream_chunks(
                            request_params, on_content_token, on_reasoning_token, on_tools_detected
                        )
                    if result.usage:
                        span.llm_attrs.prompt_tokens = result.usage.get("prompt_tokens", 0)
                        span.llm_attrs.completion_tokens = result.usage.get("completion_tokens", 0)
                        span.llm_attrs.total_tokens = result.usage.get("total_tokens", 0)
                    span.llm_attrs.finish_reason = result.finish_reason
                    span.llm_attrs.output_content_summary = result.content or ""
                    return result
            else:
                async with _get_llm_semaphore():
                    return await self._stream_chunks(
                        request_params, on_content_token, on_reasoning_token, on_tools_detected
                    )

        except Exception as e:
            logger.error("Streaming LLM call failed ({})", type(e).__name__)
            raise

    async def _stream_chunks(
        self, request_params: Dict[str, Any],
        on_content_token=None, on_reasoning_token=None, on_tools_detected=None
    ) -> LLMResponse:
        """流式读取 + 解析 chunks"""
        stream = await self.client.chat.completions.create(**request_params)
        try:
            response = await self._consume_stream(
                stream, on_content_token, on_reasoning_token, on_tools_detected
            )
        finally:
            # 断开连接或回调抛错也需要归还 HTTP 连接。
            close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
            if close is not None:
                try:
                    result = close()
                    if isawaitable(result):
                        await result
                except Exception as exc:
                    logger.warning("LLM stream cleanup failed ({})", type(exc).__name__)

        return await self._recover_tool_text(request_params, response, on_content_token)

    @staticmethod
    async def _consume_stream(
        stream: Any, on_content_token=None, on_reasoning_token=None, on_tools_detected=None
    ) -> LLMResponse:
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_call_accum: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        tools_notified = False
        usage = None

        body, reasoning = ToolMarkupGuard(), ToolMarkupGuard()

        def emit(text, parts, callback):
            if text:
                parts.append(text)
                if callback:
                    callback(text)

        async for chunk in stream:
            if hasattr(chunk, 'usage') and chunk.usage:
                usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                    "total_tokens": chunk.usage.total_tokens,
                }

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            delta = choice.delta

            if choice.finish_reason:
                finish_reason = choice.finish_reason

            if delta.content:
                emit(body.feed(delta.content), content_parts, on_content_token)
            if getattr(delta, "reasoning_content", None):
                emit(reasoning.feed(delta.reasoning_content), reasoning_parts, on_reasoning_token)

            if delta.tool_calls:
                if not tools_notified and on_tools_detected:
                    on_tools_detected()
                    tools_notified = True
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in tool_call_accum:
                        tool_call_accum[idx] = {"id": "", "name": "", "arguments": ""}

                    entry = tool_call_accum[idx]
                    if tc_delta.id:
                        entry["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            entry["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            entry["arguments"] += tc_delta.function.arguments

        emit(body.finish(), content_parts, on_content_token)
        emit(reasoning.finish(), reasoning_parts, on_reasoning_token)
        parsed_tool_calls = []
        for idx in sorted(tool_call_accum.keys()):
            entry = tool_call_accum[idx]
            try:
                args = json.loads(entry["arguments"]) if entry["arguments"] else {}
            except json.JSONDecodeError:
                args = {}
            parsed_tool_calls.append(ToolCall(
                id=entry["id"],
                name=entry["name"],
                arguments=args
            ))

        content = "".join(content_parts).strip() or None
        if body.blocked and (parsed_tool_calls or not on_content_token or not strip_final_marker(content or "")):
            content = None
        reasoning_content = "".join(reasoning_parts) or None

        return LLMResponse(
            content=content,
            malformed_tool_text=body.blocked,
            tool_calls=parsed_tool_calls,
            finish_reason=finish_reason,
            reasoning_content=reasoning_content,
            usage=usage
        )

    def create_tool_message(
        self,
        tool_call_id: str,
        tool_name: str,
        result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        创建工具执行结果消息

        Args:
            tool_call_id: 工具调用ID
            tool_name: 工具名称
            result: 工具执行结果

        Returns:
            工具消息字典
        """
        return {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": json.dumps(result, ensure_ascii=False)
        }


def _is_retryable(error: Exception) -> bool:
    """判断 LLM 调用异常是否可重试

    - HTTP 429 (Rate Limit): 可重试
    - HTTP 5xx / 网络错误 / 超时: 可重试
    - HTTP 4xx (除 429): 不可重试（客户端错误）
    """
    error_str = str(error).lower()

    # 429 Rate Limit 可重试
    if '429' in error_str:
        return True

    # 4xx 客户端错误不重试
    _non_retryable_codes = ['400', '401', '403', '404', '422']
    if any(code in error_str for code in _non_retryable_codes):
        return False

    # 5xx / 网络 / 超时 可重试
    _retryable_keywords = [
        '500', '502', '503', '504',
        'timeout', 'connection', 'reset', 'refused',
        'internal', 'unavailable', 'rate limit',
    ]
    return any(kw in error_str for kw in _retryable_keywords)
