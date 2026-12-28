import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { createPinia } from 'pinia'
import { enableAutoUnmount, flushPromises, mount } from '@vue/test-utils'
import { createMemoryHistory, createRouter } from 'vue-router'
import { nextTick } from 'vue'
import { getSessions, deleteSession } from '../../../api/session'
import { getPersonalInfo } from '../../../api/personal'
import { useAuthStore } from '../../../stores/auth'
import { useChatStore } from '../../../stores/chat'
import type { SessionItem } from '../../../types'
import CSidebar from '../CSidebar.vue'

vi.mock('../../../api/session', () => ({
  getSessions: vi.fn(),
  deleteSession: vi.fn(),
  getSessionDetail: vi.fn(),
}))
vi.mock('../../../api/personal', () => ({
  getPersonalInfo: vi.fn(async () => ({ pending_items: [] })),
}))

enableAutoUnmount(afterEach)
beforeEach(() => {
  vi.clearAllMocks()
  vi.spyOn(window, 'confirm').mockReturnValue(true)
})
afterEach(() => vi.restoreAllMocks())

function page(start: number, count = 20): SessionItem[] {
  return Array.from({ length: count }, (_, i) => ({
    session_id: 's' + (start + i),
    first_question: '问题' + (start + i),
    created_at: '2026-01-01T12:00:00',
    message_count: 2,
    mode: 'single',
    total_tokens: 0,
    parallel_efficiency: 0,
    information_coverage: 0,
    redundancy: 0,
  }))
}

function user(id: string) {
  return { user_id: id, role: 'user' as const, username: id }
}

function deferred<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

async function setup() {
  const pinia = createPinia()
  const auth = useAuthStore(pinia)
  auth.user = user('alice')
  const chat = useChatStore(pinia)
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      { path: '/chat/:sessionId', name: 'ChatSession', component: { template: '<div />' } },
      { path: '/:pathMatch(.*)*', component: { template: '<div />' } },
    ],
  })
  await router.push('/chat')
  const view = mount(CSidebar, { global: { plugins: [pinia, router] } })
  await flushPromises()
  const rows = () => view.findAll('div.truncate').map((el) => el.text())
  const more = () => view.findAll('button').find((b) => /加载更多|点击重试/.test(b.text()))!
  const remove = () => view.get('button[aria-label="删除会话"]').trigger('click')
  return { auth, chat, router, view, rows, more, remove }
}

it('首次只取 20 条，分页在途只发一次，失败保留当前页，重试去重', async () => {
  const wait = deferred<SessionItem[]>()
  vi.mocked(getSessions)
    .mockResolvedValueOnce(page(0))
    .mockRejectedValueOnce(new Error())
    .mockReturnValueOnce(wait.promise)
  const { rows, more, view } = await setup()
  expect(getSessions).toHaveBeenCalledWith(20, 0)
  expect(rows()).toHaveLength(20)
  const first = more()
  await Promise.all([first.trigger('click'), first.trigger('click')])
  await flushPromises()
  expect(getSessions).toHaveBeenCalledTimes(2)
  expect(more().text()).toContain('点击重试')
  expect(rows()).toHaveLength(20)
  await more().trigger('click')
  expect(getSessions).toHaveBeenLastCalledWith(20, 20)
  expect(view.get('[role=status]').text()).toContain('加载中')
  wait.resolve(page(19, 3))
  await flushPromises()
  expect(rows()).toHaveLength(22)
  expect(rows().at(-1)).toBe('问题21')
  expect(more()).toBeUndefined()
})

it('流式新会话不占 offset，中断移除占位，重试落库更新当前条，不刷新全部会话或档案', async () => {
  vi.mocked(getSessions).mockResolvedValueOnce(page(0)).mockResolvedValueOnce([])
  const { chat, rows, more } = await setup()
  chat.messages = [
    { id: 'u', role: 'user', content: '新问题', timestamp: '' },
    { id: 'a', role: 'assistant', content: '', timestamp: '' },
  ]
  chat.isStreaming = true
  chat.sessionId = 'new'
  await nextTick()
  expect(rows()[0]).toBe('新问题')
  chat.messages[1].interrupted = true
  chat.isStreaming = false
  await nextTick()
  expect(rows()).toHaveLength(20)
  chat.messages[1] = {
    id: 'restored',
    role: 'assistant',
    content: '已保存',
    fromHistory: true,
    timestamp: '',
    assistantMessageId: 'new-1',
  }
  await flushPromises()
  expect(rows()[0]).toBe('新问题')
  expect(rows()).toHaveLength(21)
  expect(getSessions).toHaveBeenCalledTimes(1)
  expect(getPersonalInfo).toHaveBeenCalledTimes(1)
  await more().trigger('click')
  expect(getSessions).toHaveBeenLastCalledWith(20, 21)
})

it('浏览旧会话不会改排序，追问成功后仅将当前会话提升到第一位', async () => {
  vi.mocked(getSessions).mockResolvedValueOnce(page(0, 3))
  const { chat, rows, router } = await setup()
  await router.push('/chat/s2')
  chat.loadingHistory = true
  chat.sessionId = 's2'
  chat.messages = [
    { id: 'm', role: 'assistant', content: '旧回答', timestamp: '', assistantMessageId: 'old' },
  ]
  chat.loadingHistory = false
  await nextTick()
  expect(rows()).toEqual(['问题0', '问题1', '问题2'])
  chat.isStreaming = true
  chat.messages.push({ id: 'a', role: 'assistant', content: '追问回答', timestamp: '' })
  chat.messages[1].assistantMessageId = 'new'
  chat.isStreaming = false
  await flushPromises()
  expect(rows()).toEqual(['问题2', '问题0', '问题1'])
  expect(getSessions).toHaveBeenCalledTimes(1)
})

it('删除使在途旧分页失效，下一页从校正后的 offset 开始', async () => {
  const wait = deferred<SessionItem[]>()
  vi.mocked(getSessions)
    .mockResolvedValueOnce(page(0))
    .mockReturnValueOnce(wait.promise)
    .mockResolvedValueOnce(page(20, 1))
  const { rows, more, remove, router, chat } = await setup()
  await router.push('/chat/s0')
  chat.sessionId = 's0'
  await more().trigger('click')
  await remove()
  await flushPromises()
  expect(deleteSession).toHaveBeenCalledWith('s0')
  expect(chat.sessionId).toBeNull()
  expect(router.currentRoute.value.path).toBe('/chat')
  wait.resolve(page(0, 2))
  await flushPromises()
  expect(rows()).toHaveLength(19)
  expect(rows()).not.toContain('问题0')
  await more().trigger('click')
  expect(getSessions).toHaveBeenLastCalledWith(20, 19)
})

it('账号来回切换时丢弃旧请求和旧删除回执，删除失败可重试', async () => {
  const wait = deferred<SessionItem[]>()
  const deleted = deferred<void>()
  vi.mocked(getSessions)
    .mockResolvedValueOnce(page(0, 1))
    .mockReturnValueOnce(wait.promise)
    .mockResolvedValueOnce(page(0, 1))
  vi.mocked(deleteSession)
    .mockReturnValueOnce(deleted.promise)
    .mockRejectedValueOnce(new Error())
    .mockResolvedValueOnce()
  const { auth, rows, remove, view } = await setup()
  await remove()
  auth.user = user('bob')
  await nextTick()
  expect(rows()).toHaveLength(0)
  auth.user = user('alice')
  await flushPromises()
  wait.resolve(page(42, 1))
  deleted.resolve()
  await flushPromises()
  expect(rows()).toEqual(['问题0'])
  await remove()
  await flushPromises()
  expect(view.get('[role=alert]').text()).toContain('删除未完成')
  await remove()
  await flushPromises()
  expect(rows()).toHaveLength(0)
  expect(view.find('[role=alert]').exists()).toBe(false)
})
