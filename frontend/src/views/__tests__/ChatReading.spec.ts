import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { createMemoryHistory, createRouter } from 'vue-router'
import { getFeedback } from '../../api/evolution'
import { getSessionDetail } from '../../api/session'
import { useAuthStore } from '../../stores/auth'
import { useChatStore } from '../../stores/chat'
import ChatView from '../ChatView.vue'

vi.mock('../../api/session', () => ({ getSessionDetail: vi.fn() }))
vi.mock('../../api/evolution', () => ({ getFeedback: vi.fn(), submitFeedback: vi.fn() }))

beforeEach(() => vi.resetAllMocks())
afterEach(() => vi.unstubAllGlobals())

async function setup() {
  const pinia = createPinia()
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [{ path: '/chat', name: 'Chat', component: ChatView, meta: { portal: 'c' } }],
  })
  await router.push('/chat')
  const view = mount(ChatView, { global: { plugins: [pinia, router] } })
  const chat = useChatStore(pinia)
  let stream!: ReadableStreamDefaultController<Uint8Array>
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        stream = controller
      },
    }),
  )
  const fetch = vi.fn().mockResolvedValueOnce(response)
  vi.stubGlobal('fetch', fetch)
  const emit = (event: string, data: object) =>
    stream.enqueue(new TextEncoder().encode(JSON.stringify({ event, data }) + '\n'))
  return { view, chat, fetch, emit, stream }
}

const savedTurn = (question = '示例') => ({
  user_message: { content: question },
  assistant_message: {
    content: '服务器原答',
    assistant_message_id: '13',
    agent_events: [{ event: 'immediate_warning', data: { message: '历史风险提示' } }],
  },
})

describe('问答的阅读和追问', () => {
  it('按需篇幅默认不传，新访客示例直接提问，流结束后仅真实来源可点击，追问先编辑', async () => {
    const { view, emit, fetch } = await setup()
    await view.get('[aria-label="示例问题"] button').trigger('click')
    const body = JSON.parse(fetch.mock.calls[0][1].body)
    expect(body.question).toContain('睡眠')
    expect(body).not.toHaveProperty('answer_style')
    const answer = '重点[1] 未对应[2] 未知[3]\n\n详细说明'
    const citations = [
      { index: 1, source: '资料原文', snippet: '样例证据' },
      { index: 2, content: ' ' },
    ]
    emit('agent_content_delta', { data: { token: answer } })
    await flushPromises()
    expect(view.find('.citation-ref').exists()).toBe(false)
    emit('suggestions', { suggestions: ['怎样记录？', '怎样记录？', ''] })
    emit('done', { answer, assistant_message_id: '23', citations })
    await flushPromises()
    expect(getFeedback).not.toHaveBeenCalled()
    expect(view.findAll('.citation-ref')).toHaveLength(1)
    expect(view.get('.markdown-body').text()).toContain('详细说明')
    expect(view.get('summary').text()).toContain('知识库参考资料（1）')
    await view.get('.citation-ref').trigger('click')
    await flushPromises()
    expect(document.body.querySelector('.citation-popover')?.textContent).toContain('样例证据')
    document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))
    await flushPromises()
    expect(document.body.querySelector('.citation-popover')).toBeNull()
    const chips = view.findAll('[aria-label="追问建议"] button')
    expect(chips).toHaveLength(1)
    await chips[0].trigger('click')
    expect(view.get('textarea').element.value).toBe('怎样记录？')
    expect(fetch).toHaveBeenCalledTimes(1)
    view.unmount()
  })

  it('风险提示仅展示纯文本，跨中断与手动重试保留，草稿和问题均不重复', async () => {
    const { view, chat, emit, fetch } = await setup()
    await view.get('select[aria-label="回答篇幅"]').setValue('detailed')
    await view.get('textarea').setValue('示例')
    await view.get('button[title="发送"]').trigger('click')
    emit('thinking_progress', { stage: 'safety' })
    emit('immediate_warning', { message: '<em>风险信息</em>' })
    emit('immediate_warning', { message: '<em>风险信息</em>' })
    emit('immediate_warning', { message: {} })
    emit('agent_content_delta', { data: { token: '旧片段' } })
    emit('thinking_progress', { stage: 'verify' })
    await flushPromises()
    expect(view.text()).toContain('正在核对医疗建议')
    expect(view.get('[role="alert"]').find('em').exists()).toBe(false)
    expect(chat.messages[1].warnings).toEqual(['<em>风险信息</em>'])
    await view.get('textarea').setValue('保留草稿')
    await view.get('[aria-label="停止生成"]').trigger('click')
    fetch.mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"新回答"}}'))
    await view.get('[role="status"] button').trigger('click')
    await flushPromises()
    expect(chat.messages).toHaveLength(2)
    expect(view.text()).not.toContain('旧片段')
    expect(view.get('[role="alert"]').text()).toContain('风险信息')
    expect(view.get('textarea').element.value).toBe('保留草稿')
    expect(view.get('.markdown-body').text()).toBe('新回答')
    expect(getSessionDetail).not.toHaveBeenCalled()
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toMatchObject({
      answer_style: 'detailed',
      question: '示例',
    })
    view.unmount()
  })

  it('已有持久化完整回答时复用原答，评分滚入视口后只读取一次', async () => {
    let enter!: () => void
    const disconnect = vi.fn()
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        constructor(callback: (items: { isIntersecting: boolean }[]) => void) {
          enter = () => callback([{ isIntersecting: true }])
        }
        observe() {}
        disconnect = disconnect
      },
    )
    const { view, chat, fetch, emit, stream } = await setup()
    const pending = chat.sendMessage('示例')
    emit('start', { session_id: 's1' })
    stream.close()
    await pending
    vi.mocked(getSessionDetail).mockResolvedValueOnce({ session_id: 's1', turns: [savedTurn()] })
    await Promise.all([chat.retryLast(), chat.retryLast()])
    await flushPromises()
    expect(getSessionDetail).toHaveBeenCalledTimes(1)
    expect(fetch).toHaveBeenCalledTimes(1)
    expect(chat.messages).toHaveLength(2)
    expect(view.get('.markdown-body').text()).toBe('服务器原答')
    expect(view.get('[role="alert"]').text()).toContain('历史风险提示')
    expect(getFeedback).not.toHaveBeenCalled()
    enter()
    enter()
    expect(getFeedback).toHaveBeenCalledExactlyOnceWith('13')
    expect(disconnect).toHaveBeenCalled()
    view.unmount()
  })

  it.each([
    ['之前的另一问题', '服务器原答', 2],
    ['示例', '重新生成', 3],
  ] as const)(
    '前一轮中断且未收到确认，前一问为「%s」时应显示「%s」',
    async (first, expected, requests) => {
      const { view, chat, fetch, emit } = await setup()
      const stopped = chat.sendMessage(first)
      emit('start', { session_id: 's1' })
      await flushPromises()
      chat.stopGenerating()
      await stopped
      fetch.mockResolvedValueOnce(new Response('{"event":"start","data":{"session_id":"s1"}}'))
      await chat.sendMessage('示例')
      vi.mocked(getSessionDetail).mockResolvedValueOnce({ session_id: 's1', turns: [savedTurn()] })
      fetch.mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"重新生成"}}'))
      await chat.retryLast()
      expect(fetch).toHaveBeenCalledTimes(requests)
      expect(chat.messages).toHaveLength(4)
      expect(chat.messages[1].interrupted).toBe(true)
      expect(chat.messages[3].content).toBe(expected)
      view.unmount()
    },
  )

  it.each([
    ['12', '服务器原答'],
    ['99', '重新生成'],
  ])('重复提问时核对已确认的回答 ID %s', async (id, expected) => {
    const { view, chat, fetch, emit } = await setup()
    const first = chat.sendMessage('示例')
    emit('start', { session_id: 's1' })
    emit('done', { answer: '第一轮', assistant_message_id: '12' })
    await first
    fetch.mockResolvedValueOnce(new Response(''))
    await chat.sendMessage('示例')
    const previous = savedTurn()
    previous.assistant_message.assistant_message_id = id
    vi.mocked(getSessionDetail).mockResolvedValueOnce({
      session_id: 's1',
      turns: [previous, savedTurn()],
    })
    fetch.mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"重新生成"}}'))
    await chat.retryLast()
    expect(chat.messages.map((m) => m.content)).toEqual(['示例', '第一轮', '示例', expected])
    view.unmount()
  })

  it('不同问题的记录不复用，保留原上下文，不重复插入用户问题', async () => {
    const { view, chat, fetch, emit } = await setup()
    const pending = chat.sendMessage('示例', ['/uploads/test.png'], { task_id: 'one' })
    emit('start', { session_id: 's1' })
    emit('error', { error: '服务异常' })
    await pending
    vi.mocked(getSessionDetail).mockResolvedValueOnce({
      session_id: 's1',
      turns: [savedTurn('旧问题')],
    })
    fetch.mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"重新生成"}}'))
    await chat.retryLast()
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toMatchObject({
      images: ['/uploads/test.png'],
      context: { task_id: 'one' },
      session_id: 's1',
    })
    expect(chat.messages.map((item) => item.content)).toEqual(['示例', '重新生成'])
    view.unmount()
  })

  it('重试核对记录期间切换会话，不继续请求或写回旧数据', async () => {
    const { view, chat, fetch, emit, stream } = await setup()
    const pending = chat.sendMessage('示例')
    emit('start', { session_id: 's1' })
    stream.close()
    await pending
    let resolve!: (value: unknown) => void
    vi.mocked(getSessionDetail).mockReturnValueOnce(
      new Promise((done) => {
        resolve = done
      }),
    )
    const retry = chat.retryLast()
    await chat.sendMessage('不应发送')
    expect(chat.checkingRetry).toBe(true)
    chat.clearChat()
    resolve({ session_id: 's1', turns: [savedTurn()] })
    await retry
    expect(chat.messages).toHaveLength(0)
    expect(chat.checkingRetry).toBe(false)
    expect(fetch).toHaveBeenCalledOnce()
    view.unmount()
  })

  it('篇幅与推理档位独立，账号切换不串用偏好，禁用存储也能手选', async () => {
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => values.get(key),
      setItem: (key: string, value: string) => values.set(key, value),
    })
    const pinia = createPinia()
    const auth = useAuthStore(pinia)
    const account = (id: string) => ({ user_id: id, username: id, role: 'user' as const })
    auth.user = account('one')
    const chat = useChatStore(pinia)
    chat.answerStyle = 'concise'
    expect(chat.effort).toBe('low')
    auth.user = account('two')
    expect(chat.answerStyle).toBe('auto')
    chat.answerStyle = 'detailed'
    auth.user = account('one')
    expect(chat.answerStyle).toBe('concise')
    vi.stubGlobal('localStorage', undefined)
    auth.user = account('three')
    expect(chat.answerStyle).toBe('auto')
    chat.answerStyle = 'detailed'
    expect(chat.answerStyle).toBe('detailed')
  })
})

describe('多屏回答的阅读位置', () => {
  function simulateViewport(el: HTMLElement) {
    let top = 600
    Object.defineProperties(el, {
      scrollHeight: { configurable: true, value: 1000 },
      clientHeight: { configurable: true, value: 400 },
      scrollTop: {
        configurable: true,
        get: () => top,
        set: (value: number) => {
          top = Math.max(0, Math.min(value, el.scrollHeight - el.clientHeight))
        },
      },
    })
  }

  it('用户上滑后保留阅读位置和未发送草稿，可一键回到底部', async () => {
    const { view, emit } = await setup()
    await view.get('[aria-label="示例问题"] button').trigger('click')
    emit('start', { session_id: 'scroll-test' })
    await flushPromises()
    const list = view.get<HTMLElement>('[aria-label="对话记录"]')
    const el = list.element
    simulateViewport(el)
    el.scrollTop = 135
    await list.trigger('scroll')
    expect(view.get('.effort-bar').text()).toContain('回到底部')
    expect(list.text()).not.toContain('回到底部')
    await view.get('textarea').setValue('先写下的追问')
    emit('agent_content_delta', { data: { token: '首句' } })
    await flushPromises()
    expect(el.scrollTop).toBe(135)
    emit('done', { answer: '首句和后续内容', citations: [] })
    await flushPromises()
    expect(el.scrollTop).toBe(135)
    const latest = view.findAll('button').find((btn) => btn.text() === '查看新内容')!
    await latest.trigger('click')
    await flushPromises()
    expect(el.scrollTop).toBe(600)
    expect(view.text()).not.toContain('查看新内容')
    expect(view.get('textarea').element.value).toBe('先写下的追问')
    view.unmount()
  })

  it('一次性到达的长回复从头开始阅读，清空会话后按钮消失', async () => {
    const { view, chat, emit } = await setup()
    await view.get('[aria-label="示例问题"] button').trigger('click')
    emit('start', { session_id: 'checked' })
    emit('thinking_progress', { stage: 'verify' })
    await flushPromises()
    const el = view.get<HTMLElement>('[aria-label="对话记录"]').element
    simulateViewport(el)
    const answer = view.get<HTMLElement>('[data-latest-reply]').element
    Object.defineProperty(answer, 'offsetHeight', { configurable: true, value: 700 })
    vi.spyOn(answer, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, -300, 360, 700))
    emit('done', { answer: '请先读开头。'.repeat(80), citations: [] })
    await flushPromises()
    expect(el.scrollTop).toBe(300)
    expect(view.text()).toContain('回到底部')
    chat.clearChat()
    await flushPromises()
    expect(view.text()).not.toContain('回到底部')
    view.unmount()
  })
})
