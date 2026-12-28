import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useChatStore } from '../../stores/chat'
import { useSSE } from '../useSSE'

function liveStream() {
  let source!: ReadableStreamDefaultController<Uint8Array>
  const cancel = vi.fn()
  const response = new Response(
    new ReadableStream({
      start(controller) {
        source = controller
      },
      cancel,
    }),
  )
  const send = (s: string) => source.enqueue(new TextEncoder().encode(s))
  return { response, send, cancel }
}

describe('长连接恢复', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    setActivePinia(createPinia())
  })
  afterEach(() => {
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('连接无响应时只终止一次，不代替用户重发请求', async () => {
    const fetch = vi.fn(
      (_url: string, init: RequestInit) =>
        new Promise((_resolve, reject) => {
          init.signal?.addEventListener('abort', () =>
            reject(new DOMException('abort', 'AbortError')),
          )
        }),
    )
    vi.stubGlobal('fetch', fetch)
    const onError = vi.fn()
    const onStreamEnd = vi.fn()
    const pending = useSSE().connect('/stream', {}, { onError, onStreamEnd })
    await vi.advanceTimersByTimeAsync(60_001)
    await pending
    expect(fetch).toHaveBeenCalledOnce()
    expect(onError).toHaveBeenCalledOnce()
    expect(onStreamEnd).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('中断时保留已经显示的文字和风险提醒并允许手动重试', async () => {
    const stream = liveStream()
    const fetch = vi.fn().mockResolvedValue(stream.response)
    vi.stubGlobal('fetch', fetch)
    const chat = useChatStore()
    const pending = chat.sendMessage('测试')
    stream.send('{"event":"immediate_warning","data":{"message":"及时就医"}}\n')
    stream.send('{"event":"agent_content_delta","data":{"data":{"token":"回答的第一段"}}}\n')
    await vi.advanceTimersByTimeAsync(59_999)
    expect(chat.isStreaming).toBe(true)
    await vi.advanceTimersByTimeAsync(2)
    await pending
    expect(chat.isStreaming).toBe(false)
    expect(chat.messages.at(-1)).toMatchObject({
      warnings: ['及时就医'],
      content: '回答的第一段',
      interrupted: true,
    })
    expect(chat.error).toContain('检查网络')
    expect(stream.cancel).toHaveBeenCalledOnce()
    expect(fetch).toHaveBeenCalledOnce()
  })

  it('问卷和推理期间只有空行也保持连接，终态后取消定时器', async () => {
    const stream = liveStream()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(stream.response))
    const onError = vi.fn()
    const onDone = vi.fn()
    const pending = useSSE().connect('/stream', {}, { onError, onDone })
    stream.send('{"event":"agent_questionnaire","data":{}}\n')
    for (let i = 0; i < 10; i++) {
      await vi.advanceTimersByTimeAsync(15_000)
      stream.send('\n')
    }
    stream.send('{"event":"done","data":{"answer":"已完成"}}\n')
    await pending
    await vi.advanceTimersByTimeAsync(65_000)
    expect(onDone).toHaveBeenCalledOnce()
    expect(onError).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('替换及主动取消连接不会误伤新请求', async () => {
    const one = liveStream(),
      two = liveStream()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValueOnce(one.response).mockResolvedValueOnce(two.response),
    )
    const stream = useSSE()
    const onError = vi.fn()
    const first = stream.connect('/old', {}, { onError })
    await vi.advanceTimersByTimeAsync(50_000)
    const second = stream.connect('/new', {}, { onError })
    await vi.advanceTimersByTimeAsync(20_000)
    expect(one.cancel).toHaveBeenCalledOnce()
    expect(two.cancel).not.toHaveBeenCalled()
    stream.disconnect()
    await Promise.all([first, second])
    await vi.advanceTimersByTimeAsync(60_001)
    expect(onError).not.toHaveBeenCalled()
    expect(vi.getTimerCount()).toBe(0)
  })
})
