import { afterEach, describe, expect, it, vi } from 'vitest'
import { createPinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { nextTick, watch } from 'vue'
import { createMemoryHistory, createRouter } from 'vue-router'
import { useChatStore } from '../../stores/chat'
import ChatView from '../ChatView.vue'

afterEach(() => vi.unstubAllGlobals())

function mockStream() {
  let stream!: ReadableStreamDefaultController<Uint8Array>
  const cancel = vi.fn()
  const response = new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        stream = controller
      },
      cancel,
    }),
  )
  const fetch = vi.fn().mockResolvedValueOnce(response)
  vi.stubGlobal('fetch', fetch)
  const schedule = vi.fn((_cb: FrameRequestCallback) => 42)
  const unschedule = vi.fn()
  vi.stubGlobal('requestAnimationFrame', schedule)
  vi.stubGlobal('cancelAnimationFrame', unschedule)
  const emit = (event: string, data: object) =>
    stream.enqueue(new TextEncoder().encode(JSON.stringify({ event, data }) + '\n'))
  const delta = (token: string) => emit('agent_content_delta', { data: { token, is_final: true } })
  return { emit, delta, fetch, cancel, schedule, unschedule }
}

describe('聊天流的首字、分片和停止交互', () => {
  it('首字不等下一帧，后续突发的 250 个分片只更新一次，校正终态不等待 EOF', async () => {
    const chat = useChatStore(createPinia())
    const { emit, delta, schedule, unschedule, cancel } = mockStream()
    const sent = chat.sendMessage('测试')
    const msg = chat.messages[1]
    const updates = vi.fn()
    const stop = watch(() => msg.content, updates, { flush: 'sync' })
    expect(msg.isConnecting).toBe(true)
    emit('start', { session_id: 's1' })
    delta(' ')
    await flushPromises()
    expect(msg.content).toBe('')
    expect(msg.isConnecting).toBe(false)
    expect(schedule).not.toHaveBeenCalled()

    delta('首')
    for (let i = 0; i < 250; i++) delta('字')
    await flushPromises()
    expect(msg.content).toBe(' 首')
    expect(updates).toHaveBeenCalledOnce()
    expect(schedule).toHaveBeenCalledOnce()
    schedule.mock.calls[0][0](1)
    expect(updates).toHaveBeenCalledTimes(2)
    expect(msg.content).toBe(' 首' + '字'.repeat(250))

    delta('未校正')
    emit('done', { answer: '最终校正' })
    await sent
    expect(msg.content).toBe('最终校正')
    expect(unschedule).toHaveBeenCalledWith(42)
    expect(cancel).toHaveBeenCalledOnce()
    expect(chat.isStreaming).toBe(false)
    stop()
  })

  it('发送后立即提示，允许先写追问，停止后保留已到达的分片和草稿', async () => {
    const { emit, delta, fetch, cancel, unschedule } = mockStream()
    const router = createRouter({
      history: createMemoryHistory(),
      routes: [{ path: '/chat', name: 'Chat', component: ChatView, meta: { portal: 'c' } }],
    })
    await router.push('/chat')
    const wrapper = mount(ChatView, { global: { plugins: [createPinia(), router] } })
    const input = wrapper.get('textarea')
    await input.setValue('你好')
    await input.trigger('keydown', { key: 'Enter' })
    expect(wrapper.text()).toContain('正在发送')
    expect(wrapper.text()).not.toContain('思考中')
    emit('start', { session_id: 's1' })
    await flushPromises()
    expect(wrapper.text()).toContain('思考中')
    expect(input.attributes('disabled')).toBeUndefined()
    await input.setValue('还有呢')
    await input.trigger('keydown', { key: 'Enter' })
    expect(fetch).toHaveBeenCalledOnce()
    delta('第一段')
    delta('与第二段')
    await flushPromises()
    expect(wrapper.get('.markdown-body').text()).toBe('第一段')
    await wrapper.get('[aria-label="停止生成"]').trigger('click')
    await flushPromises()
    expect(unschedule).toHaveBeenCalledWith(42)
    expect(fetch.mock.calls[0][1].signal.aborted).toBe(true)
    expect(cancel).toHaveBeenCalledOnce()
    expect(wrapper.get('.markdown-body').text()).toBe('第一段与第二段')
    expect(wrapper.text()).toContain('回答不完整')
    expect(input.element.value).toBe('还有呢')
    fetch.mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"继续"}}'))
    await wrapper.get('button[title="发送"]').trigger('click')
    await flushPromises()
    expect(JSON.parse(fetch.mock.calls[1][1].body)).toMatchObject({
      question: '还有呢',
      session_id: 's1',
    })
    expect(wrapper.text()).toContain('继续')
    wrapper.unmount()
  })

  it.each(['done', 'error'])('在动画帧挂起时收到 %s 仍保留所有正文', async (event) => {
    const chat = useChatStore(createPinia())
    const { emit, delta, cancel } = mockStream()
    const sent = chat.sendMessage('测试')
    delta('第一段')
    delta('第二段')
    emit(event, event === 'done' ? {} : { error: '服务异常' })
    await sent
    expect(chat.messages[1].content).toBe('第一段第二段')
    expect(chat.messages[1].interruptionReason).toBe(event === 'done' ? undefined : '服务异常')
    expect(cancel).toHaveBeenCalledOnce()
    expect(chat.isStreaming).toBe(false)
  })

  it('请求在收到首条事件前异常断开后仍可重新发送', async () => {
    const chat = useChatStore(createPinia())
    const fetch = vi
      .fn()
      .mockRejectedValueOnce(new DOMException('network', 'AbortError'))
      .mockResolvedValueOnce(new Response('{"event":"done","data":{"answer":"已恢复"}}'))
    vi.stubGlobal('fetch', fetch)
    await chat.sendMessage('测试')
    expect(chat.messages[1].interruptionReason).toContain('网络连接中断')
    expect(chat.messages[1].isConnecting).toBe(false)
    expect(chat.isStreaming).toBe(false)
    await chat.sendMessage('测试')
    expect(chat.messages[3].content).toBe('已恢复')
    expect(chat.error).toBeNull()
  })

  it('停止问卷后旧请求的回执不改变下一轮状态', async () => {
    const chat = useChatStore(createPinia())
    const { emit, fetch } = mockStream()
    const sent = chat.sendMessage('测试')
    emit('start', { session_id: 's1' })
    emit('agent_questionnaire', { data: { questionnaire_id: 'q1' } })
    await flushPromises()
    let resolve!: (result: Response) => void
    fetch.mockReturnValueOnce(new Promise<Response>((done) => (resolve = done)))
    const reply = chat.submitAnswers('q1', {})
    chat.stopGenerating()
    chat.stopGenerating()
    await sent
    expect(chat.messages[1].questionnaire).toBeUndefined()
    expect(chat.messages[1].interruptionReason).toBe('已停止生成。')
    const next = mockStream()
    const sentAgain = chat.sendMessage('新问题')
    next.emit('agent_questionnaire', { data: { questionnaire_id: 'q1' } })
    await flushPromises()
    resolve(Response.json({ success: true }))
    await reply
    expect(chat.messages[3].questionnaire?.questionnaire_id).toBe('q1')
    chat.clearChat()
    await sentAgain
    await nextTick()
    expect(chat.messages).toEqual([])
    expect(chat.error).toBeNull()
  })
})
