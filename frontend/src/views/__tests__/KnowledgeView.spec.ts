import { afterEach, expect, it, vi } from 'vitest'
import { flushPromises, mount } from '@vue/test-utils'
import api from '../../api/client'
import KnowledgeView from '../KnowledgeView.vue'

vi.mock('../../api/client', () => ({
  default: { get: vi.fn(), put: vi.fn(), post: vi.fn(), delete: vi.fn() },
}))
afterEach(() => vi.resetAllMocks())

async function documents() {
  vi.mocked(api.get).mockResolvedValueOnce({
    data: { documents: ['A', 'B'].map((doc_id) => ({ doc_id, filename: doc_id })) },
  })
  const view = mount(KnowledgeView)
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
  expect(api.get).toHaveBeenCalledTimes(3)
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
  const view = mount(KnowledgeView)
  await view.get('input').setValue('示例')
  await view.get('input').trigger('keydown.enter')
  await flushPromises()
  expect(view.get('[role=alert]').text()).toContain('服务暂时离线')
  expect(view.text()).not.toContain('未找到')
  view.unmount()
})
