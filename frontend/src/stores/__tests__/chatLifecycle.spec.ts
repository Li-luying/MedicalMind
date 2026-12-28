import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { getSessionDetail } from '../../api/session'
import { useChatStore } from '../chat'
import { useSSE } from '../../composables/useSSE'

vi.mock('../../api/session', () => ({ getSessionDetail: vi.fn() }))

const detail = (sid: string) => ({
  session_id: sid,
  question: sid,
  total_tokens: 81,
  turns: [
    {
      user_message: { content: sid, images: ['/uploads/one.jpg'] },
      assistant_message: { content: '测试', total_tokens: 17 },
    },
  ],
})

beforeEach(() => {
  setActivePinia(createPinia())
  vi.resetAllMocks()
})
afterEach(() => vi.unstubAllGlobals())

describe('历史会话', () => {
  it('快速切换时只接受最后一次加载的会话，并展示本轮的用量', async () => {
    const chat = useChatStore()
    let finish!: (data: unknown) => void
    vi.mocked(getSessionDetail).mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve
      }),
    )
    vi.mocked(getSessionDetail).mockResolvedValueOnce(detail('new'))
    const loading = chat.loadHistory('old')
    await chat.loadHistory('new')
    finish(detail('old'))
    await loading
    expect(chat.sessionId).toBe('new')
    expect(chat.sessionTitle).toBe('new')
    expect(chat.messages[0].images).toEqual(['/uploads/one.jpg'])
    expect(chat.messages[1].metadata?.usage?.total_tokens).toBe(17)
  })

  it('新建会话后，延迟返回的历史不重新显示', async () => {
    const chat = useChatStore()
    vi.mocked(getSessionDetail).mockResolvedValueOnce(detail('old'))
    const loading = chat.loadHistory('old')
    chat.clearChat()
    await loading
    expect(chat.messages).toEqual([])
    expect(chat.sessionId).toBeNull()
  })

  it('加载失败不会保留上一会话的内容', async () => {
    const chat = useChatStore()
    vi.mocked(getSessionDetail)
      .mockResolvedValueOnce(detail('old'))
      .mockRejectedValueOnce(new Error('网络错误'))
    await chat.loadHistory('old')
    await chat.loadHistory('new')
    expect(chat.error).toBeTruthy()
    expect(chat.messages).toHaveLength(0)
    expect(chat.sessionId).toBeNull()
  })

  it('被拒绝的问卷回答不能显示为提交成功', async () => {
    const chat = useChatStore()
    chat.sessionId = 'sid'
    chat.messages = [
      {
        id: 'a',
        timestamp: '',
        role: 'assistant',
        content: '',
        questionnaire: { questionnaire_id: 'form', questions: [] },
      },
    ]
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(Response.json({ success: false, message: '问卷已过期' })),
    )
    await chat.submitAnswers('form', { q0: 'ok' })
    expect(chat.messages[0].questionnaireError).toContain('问卷已过期')
  })
})

describe('流式问诊边界', () => {
  it('保留末尾无换行的中文事件，支持被拆开的 UTF-8 字符', async () => {
    const raw = new TextEncoder().encode(
      '\n无效行\n{"event":"suggestions","data":{"suggestions":["你好"]}}',
    )
    const split = raw.indexOf(0xe4) + 1
    const response = new Response(
      new ReadableStream({
        start(controller) {
          controller.enqueue(raw.slice(0, split))
          controller.enqueue(raw.slice(split))
          controller.close()
        },
      }),
    )
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response))
    const onSuggestions = vi.fn()
    const onStreamEnd = vi.fn()
    await useSSE().connect('/api/test', {}, { onSuggestions, onStreamEnd })
    expect(onSuggestions).toHaveBeenCalledWith({ suggestions: ['你好'] })
    expect(onStreamEnd).toHaveBeenCalledOnce()
  })

  it('错误和结束互斥，终止后不能覆盖先前错误', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          new Response(
            '{"event":"error","data":{"error":"测试"}}\n{"event":"done","data":{"answer":"迟到"}}',
          ),
        ),
    )
    const onError = vi.fn()
    const onDone = vi.fn()
    const onStreamEnd = vi.fn()
    await useSSE().connect('/api/test', {}, { onError, onDone, onStreamEnd })
    expect(onError).toHaveBeenCalledOnce()
    expect(onDone).not.toHaveBeenCalled()
    expect(onStreamEnd).not.toHaveBeenCalled()
  })

  it('取消后不再处理旧连接返回的事件', async () => {
    const stream = useSSE()
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response('{"event":"start","data":{"session_id":"late"}}\n')),
    )
    const onStart = vi.fn()
    const pending = stream.connect('/api/test', {}, { onStart })
    stream.disconnect()
    await pending
    expect(onStart).not.toHaveBeenCalled()
  })

  it('回答中断时保留已经收到的内容，显示未完成提示并解锁输入框', async () => {
    const chat = useChatStore()
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          new Response('{"event":"agent_content_delta","data":{"data":{"token":"未完成文字"}}}\n'),
        ),
    )
    await chat.sendMessage('输入')
    expect(chat.messages[1].content).toContain('未完成文字')
    expect(chat.error).toBeTruthy()
    expect(chat.isStreaming).toBe(false)
  })
})

describe('流式速度与步骤回放', () => {
  it('先显示实际进度和首句，过滤中间结果，收到 done 立即更新完整答案并允许下一次发送', async () => {
    let stream!: ReadableStreamDefaultController<Uint8Array>
    const response = new Response(
      new ReadableStream({
        start(controller) {
          stream = controller
        },
      }),
    )
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response))
    const chat = useChatStore()
    const send = (event: string, data: unknown) =>
      stream.enqueue(new TextEncoder().encode(JSON.stringify({ event, data }) + '\n'))
    const request = chat.sendMessage('测试')
    send('thinking_progress', { stage: 'searched', count: 2, content: '内部思考' })
    send('thinking_progress', { stage: 'searched', count: 2 })
    send('agent_content_delta', { data: { token: '中间结果', is_final: false } })
    send('agent_content_delta', { data: { token: '第一句', is_final: true } })
    await vi.waitFor(() => expect(chat.messages[1].content).toBe('第一句'))
    expect(chat.messages[1].thinkingSteps).toHaveLength(1)
    expect(chat.messages[1].thinkingSteps?.[0]).toContain('2 条')
    expect(chat.messages[1].thinkingSteps?.[0]).not.toContain('内部思考')
    expect(chat.isStreaming).toBe(true)
    const answer = '校正后的答案'.repeat(100)
    send('done', { answer, time_to_first_token: 1.72 })
    stream.close()
    await request
    expect(chat.messages[1].content).toBe(answer)
    expect(chat.messages[1].metadata?.timeToFirstToken).toBe(1.72)
    expect(chat.messages[1].isStreaming).toBe(false)
    expect(chat.isStreaming).toBe(false)
  })

  it('通用回答的标识和步骤在流式展示与历史回放中保持一致', async () => {
    const chat = useChatStore()
    const steps = [
      { event: 'thinking_progress', data: { stage: 'analyze' } },
      { event: 'thinking_progress', data: { stage: 'chat' } },
    ]
    const lines = [
      ...steps,
      { event: 'agent_content_delta', data: { data: { token: '408', is_final: true } } },
      { event: 'done', data: { answer: '408' } },
    ]
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(lines.map((row) => JSON.stringify(row)).join('\n'))),
    )
    await chat.sendMessage('24×17')
    const expected = {
      content: '408',
      isGeneral: true,
      thinkingSteps: ['分析问题和回答要求', '理解你的消息，准备直接回复'],
    }
    expect(chat.messages[1]).toMatchObject(expected)
    vi.mocked(getSessionDetail).mockResolvedValueOnce({
      ...detail('math'),
      turns: [
        {
          user_message: { content: '24×17' },
          assistant_message: { content: '408', agent_events: steps },
        },
      ],
    })
    await chat.loadHistory('math')
    expect(chat.messages[1]).toMatchObject(expected)
  })

  it('没有分片的回答也能直接完成，刷新后可重新展开摘要', async () => {
    const chat = useChatStore()
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify({ event: 'done', data: { answer: '完整回答' } })),
        ),
    )
    await chat.sendMessage('测试')
    expect(chat.messages[1].content).toBe('完整回答')
    expect(chat.isStreaming).toBe(false)
    vi.mocked(getSessionDetail).mockResolvedValueOnce({
      ...detail('replay'),
      turns: [
        {
          user_message: { content: '测试' },
          assistant_message: {
            content: '完整回答',
            agent_events: [
              { event: 'thinking_progress', data: { stage: 'searched', count: 0 } },
              { event: 'thinking_progress', data: { stage: 'unknown', result: '私有数据' } },
            ],
          },
        },
      ],
    })
    await chat.loadHistory('replay')
    expect(chat.messages[1].thinkingSteps).toEqual(['知识库中没有匹配的资料'])
  })
})

describe('推理强度按账号保留', () => {
  it('实际请求使用当前强度，切换账号不会串用偏好或聊天', async () => {
    const { useAuthStore } = await import('../auth')
    const auth = useAuthStore()
    const one = { user_id: 'test-one', username: 'one', role: 'user' as const }
    const two = { user_id: 'test-two', username: 'two', role: 'user' as const }
    const preferences = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => preferences.get(key) ?? null,
      setItem: (key: string, value: string) => preferences.set(key, value),
    })
    auth.user = one
    const chat = useChatStore()
    expect(chat.effort).toBe('auto')
    chat.effort = 'low'
    const send = vi.fn().mockResolvedValue(new Response('{"event":"done","data":{"answer":"OK"}}'))
    vi.stubGlobal('fetch', send)
    await chat.sendMessage('测试')
    expect(JSON.parse(send.mock.calls[0][1].body).reasoning_effort).toBe('low')
    auth.user = two
    expect(chat.messages).toEqual([])
    expect(chat.effort).toBe('auto')
    chat.effort = 'none'
    auth.user = one
    expect(chat.effort).toBe('low')
    setActivePinia(createPinia())
    useAuthStore().user = two
    expect(useChatStore().effort).toBe('none')
  })

  it('无偏好时显式发送自动档，恢复已保存的高档时不改写存储', async () => {
    const { useAuthStore } = await import('../auth')
    const auth = useAuthStore()
    const preferences = new Map([
      ['medizj_reasoning_effort_existing', 'high'],
      ['medizj_reasoning_effort_invalid', 'obsolete'],
    ])
    const setItem = vi.fn((key: string, value: string) => preferences.set(key, value))
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => preferences.get(key) ?? null,
      setItem,
    })
    const fetch = vi
      .fn()
      .mockImplementation(async () => new Response('{"event":"done","data":{"answer":"OK"}}'))
    vi.stubGlobal('fetch', fetch)
    const chat = useChatStore()
    expect(chat.effort).toBe('auto')
    const account = (id: string) => ({ user_id: id, username: id, role: 'user' as const })
    auth.user = account('new')
    await chat.sendMessage('你好')
    expect(JSON.parse(fetch.mock.calls[0][1].body).reasoning_effort).toBe('auto')
    auth.user = account('existing')
    expect(chat.effort).toBe('high')
    await chat.sendMessage('你好')
    expect(JSON.parse(fetch.mock.calls[1][1].body).reasoning_effort).toBe('high')
    auth.user = account('invalid')
    expect(chat.effort).toBe('auto')
    expect(setItem).not.toHaveBeenCalled()
    auth.user = account('existing')
    chat.effort = 'auto'
    expect(setItem).toHaveBeenCalledWith('medizj_reasoning_effort_existing', 'auto')
    auth.user = account('new')
    chat.effort = 'medium'
    auth.user = account('existing')
    expect(chat.effort).toBe('auto')
    auth.user = account('new')
    expect(chat.effort).toBe('medium')
  })

  it('无法使用本地存储时仍可调整强度', async () => {
    const { useAuthStore } = await import('../auth')
    useAuthStore().user = { user_id: 'test', username: 'tester', role: 'user' }
    vi.stubGlobal('localStorage', undefined)
    const chat = useChatStore()
    expect(chat.effort).toBe('auto')
    chat.effort = 'xhigh'
    expect(chat.effort).toBe('xhigh')
  })
})
