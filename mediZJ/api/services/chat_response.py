"""让长时间等待中的问答连接也能被浏览器识别为存活。"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing

from anyio import CancelScope
from starlette.responses import StreamingResponse
from starlette.types import Message, Send

_HEARTBEAT_SECONDS = 15.0


class ChatStreamResponse(StreamingResponse):
    """在最终输出处计时，内部推理、问卷、图片识别和会话排队都不影响心跳。"""

    def __init__(self, stream: AsyncGenerator[str, None]) -> None:
        self._stream = stream
        super().__init__(
            stream,
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    async def stream_response(self, send: Send) -> None:
        loop = asyncio.get_running_loop()
        lock = asyncio.Lock()
        next_beat = loop.time() + _HEARTBEAT_SECONDS
        opened = False

        async def write(message: Message) -> None:
            nonlocal next_beat, opened
            async with lock:
                await send(message)
                opened = message["type"] == "http.response.start" or message.get(
                    "more_body", False
                )
                next_beat = loop.time() + _HEARTBEAT_SECONDS

        async def deliver() -> None:
            # 在同一个任务中迭代和关闭生成器，保留 Trace 上下文和断开清理顺序。
            async with aclosing(self._stream):
                await super(ChatStreamResponse, self).stream_response(write)

        task = asyncio.create_task(deliver())
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=max(0, next_beat - loop.time()))
                async with lock:
                    if task.done() or loop.time() < next_beat:
                        continue
                    if opened:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": b"\n",
                                "more_body": True,
                            }
                        )
                    next_beat = loop.time() + _HEARTBEAT_SECONDS
            await task
        finally:
            # 心跳写入失败时也要结束问答，释放问卷和会话锁。
            if not task.done():
                task.cancel()
            with CancelScope(shield=True):
                await asyncio.gather(task, return_exceptions=True)
