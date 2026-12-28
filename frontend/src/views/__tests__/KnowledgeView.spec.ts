import { afterEach, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import { createPinia } from 'pinia'
import { nextTick } from 'vue'
import { useAuthStore } from '../../stores/auth'
import api from '../../api/client'
import KnowledgeView from '../KnowledgeView.vue'

vi.mock('../../api/client', () => ({
  default: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))
afterEach(() => vi.resetAllMocks())

function mountKnowledge(role: 'admin' | 'user' = 'admin') {
  const pinia = createPinia()
  useAuthStore(pinia).user = { user_id: 'fixture', username: 'fixture', role }
  return mount(KnowledgeView, { global: { plugins: [pinia] } })
}

const classic = { data: { strategy: 'classic' } }
const adaptive = { data: { strategy: 'adaptive' } }
const endpoint = '/knowledge/rag-strategy'

async function documents() {
  vi.mocked(api.get).mockResolvedValueOnce(classic)
  vi.mocked(api.get).mockResolvedValueOnce({
    data: { documents: ['A', 'B'].map((doc_id) => ({ doc_id, filename: doc_id })) },
  })
  const view = mountKnowledge()
  const button = (text: string) => view.findAll('button').find((b) => b.text() === text)!
  await button('文档管理').trigger('click')
  await flushPromises()
  const open = (i: number) => view.findAll('button[title="查看详情"]')[i].trigger('click')
  return { view, button, open }
}

function detail(id: string) {
  return {
    data: {
      doc_id: id,
      content: id + '原文',
      chunks: [
        { milvus_id: 1, chunk_id: 0, content: id + '原' },
        { milvus_id: 2, chunk_id: 1, content: '原文' },
      ],
    },
  }
}

it('先后点开两份文档，旧请求最后返回也不会串文，编辑用去掉重叠的原文', async () => {
  const { view, button, open } = await documents()
  let first!: (value: unknown) => void
  vi.mocked(api.get)
    .mockReturnValueOnce(
      new Promise((resolve) => {
        first = resolve
      }),
    )
    .mockResolvedValueOnce(detail('B'))
  await open(0)
  expect(button('编辑').attributes('disabled')).toBeDefined()
  await open(1)
  first(detail('A'))
  await flushPromises()
  await button('编辑').trigger('click')
  expect(view.get('textarea').element.value).toBe('B原文')
  await open(0)
  expect(api.get).toHaveBeenCalledTimes(4)
  await view.get('textarea').setValue('保留草稿')
  vi.mocked(api.put).mockRejectedValueOnce(new Error('未能保存'))
  await button('保存').trigger('click')
  await flushPromises()
  expect(api.put).toHaveBeenCalledWith(
    '/knowledge/documents/B',
    expect.objectContaining({ content: '保留草稿' }),
  )
  expect(view.get('[role=alert]').text()).toContain('未能保存')
  expect(view.get('textarea').element.value).toBe('保留草稿')
  view.unmount()
})

it('载入失败不显示前一份内容，可重试，连续点击只发送一次更新', async () => {
  const { view, button, open } = await documents()
  vi.mocked(api.get)
    .mockResolvedValueOnce(detail('A'))
    .mockRejectedValueOnce(new Error('读取失败'))
    .mockResolvedValueOnce(detail('B'))
  await open(0)
  await flushPromises()
  await open(1)
  await flushPromises()
  expect(view.find('pre').exists()).toBe(false)
  expect(button('编辑').attributes('disabled')).toBeDefined()
  await button('重试').trigger('click')
  await flushPromises()
  await button('编辑').trigger('click')
  await view.get('textarea').setValue('改动')
  vi.mocked(api.put).mockResolvedValueOnce({ data: {} })
  vi.mocked(api.get)
    .mockResolvedValueOnce(detail('B'))
    .mockResolvedValueOnce({ data: { documents: [] } })
  const save = button('保存')
  await Promise.all([save.trigger('click'), save.trigger('click')])
  await flushPromises()
  expect(api.put).toHaveBeenCalledTimes(1)
  expect(view.find('textarea').exists()).toBe(false)
  view.unmount()
})

it('知识库不可用时展示错误，避免误报无结果', async () => {
  vi.mocked(api.post).mockRejectedValueOnce({
    response: { status: 503, data: { detail: '服务暂时离线' } },
  })
  vi.mocked(api.get).mockResolvedValueOnce(classic)
  const view = mountKnowledge()
  await view.get('input').setValue('示例')
  await view.get('input').trigger('keydown.enter')
  await flushPromises()
  expect(view.get('[role=alert]').text()).toContain('服务暂时离线')
  expect(view.text()).not.toContain('未找到')
  view.unmount()
})

it('普通用户不显示或请求全局问答检索策略', () => {
  const view = mountKnowledge('user')
  expect(view.text()).not.toContain('问答检索策略')
  expect(api.get).not.toHaveBeenCalled()
  expect(api.put).not.toHaveBeenCalled()
  view.unmount()
})

const classicButton = 'button[aria-label="经典混合检索"]'
const adaptiveButton = 'button[aria-label="自适应检索"]'

it('读取期间不预选默认值，切换和切回均等待服务器确认，连续点击只提交一次', async () => {
  let read!: (value: unknown) => void
  vi.mocked(api.get).mockReturnValueOnce(
    new Promise((resolve) => {
      read = resolve
    }),
  )
  const view = mountKnowledge()
  await nextTick()
  const panel = view.get('[aria-label="问答检索策略"]')
  const first = panel.get(classicButton)
  const second = panel.get(adaptiveButton)
  expect(api.get).toHaveBeenCalledExactlyOnceWith(endpoint)
  expect(panel.get('[role=status]').text()).toContain('正在读取')
  expect(panel.find('[aria-pressed=true]').exists()).toBe(false)
  expect(second.attributes('disabled')).toBeDefined()
  read(classic)
  await flushPromises()
  expect(first.attributes('aria-pressed')).toBe('true')
  expect(panel.text()).toContain('所有用户')
  expect(panel.text()).toContain('最多补检一次')
  await first.trigger('click')
  expect(api.put).not.toHaveBeenCalled()
  let finish!: (value: unknown) => void
  vi.mocked(api.put).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve
    }),
  )
  await Promise.all([second.trigger('click'), second.trigger('click')])
  expect(api.put).toHaveBeenCalledExactlyOnceWith(endpoint, { strategy: 'adaptive' })
  expect(first.attributes('disabled')).toBeDefined()
  expect(second.attributes('disabled')).toBeDefined()
  expect(panel.get('[role=status]').text()).toContain('正在切换')
  expect(second.attributes('aria-pressed')).toBe('false')
  finish(adaptive)
  await flushPromises()
  expect(panel.get('[role=status]').text()).toBe('已启用自适应检索')
  expect(second.attributes('aria-pressed')).toBe('true')
  vi.mocked(api.put).mockResolvedValueOnce(classic)
  await first.trigger('click')
  await flushPromises()
  expect(api.put).toHaveBeenLastCalledWith(endpoint, { strategy: 'classic' })
  expect(first.attributes('aria-pressed')).toBe('true')
  expect(panel.get('[role=status]').text()).toBe('已启用经典混合检索')
  view.unmount()
})

it('加载失败和未知策略均不允许直接写入，重新读取恢复已保存的自适应策略', async () => {
  vi.mocked(api.get)
    .mockRejectedValueOnce(new Error('offline'))
    .mockResolvedValueOnce({ data: { strategy: 'other' } })
    .mockResolvedValueOnce(adaptive)
  const view = mountKnowledge()
  await flushPromises()
  for (let i = 0; i < 2; i++) {
    expect(view.get('[role=alert]').text()).toContain('读取策略失败')
    expect(view.get(classicButton).attributes('disabled')).toBeDefined()
    expect(view.find('[aria-pressed=true]').exists()).toBe(false)
    await view.get('[role=alert] button').trigger('click')
    await flushPromises()
  }
  expect(view.find('[role=alert]').exists()).toBe(false)
  expect(view.get(adaptiveButton).attributes('aria-pressed')).toBe('true')
  expect(api.get).toHaveBeenCalledTimes(3)
  expect(api.put).not.toHaveBeenCalled()
  view.unmount()
})

it.each(['请求中断', '返回的策略与请求不符'])(
  '保存时%s，重新读取实际策略，不误报成功',
  async (failure) => {
    vi.mocked(api.get).mockResolvedValueOnce(classic).mockResolvedValueOnce(adaptive)
    if (failure === '请求中断') vi.mocked(api.put).mockRejectedValueOnce(new Error('timeout'))
    else vi.mocked(api.put).mockResolvedValueOnce(classic)
    const view = mountKnowledge()
    await flushPromises()
    await view.get(adaptiveButton).trigger('click')
    await flushPromises()
    expect(view.get('[role=alert]').text()).toContain('未能确认切换结果')
    expect(view.text()).not.toContain('已启用')
    expect(view.find('[aria-pressed=true]').exists()).toBe(false)
    expect(view.get(classicButton).attributes('disabled')).toBeDefined()
    await view.get('[role=alert] button').trigger('click')
    await flushPromises()
    expect(view.get(adaptiveButton).attributes('aria-pressed')).toBe('true')
    expect(api.put).toHaveBeenCalledTimes(1)
    view.unmount()
  },
)
