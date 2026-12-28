import { mount, flushPromises } from '@vue/test-utils'
import { vi, it, expect, afterEach } from 'vitest'
import api from '../../../api/client'
import ChatInput from '../ChatInput.vue'

vi.mock('../../../api/client', () => ({ default: { post: vi.fn() } }))
afterEach(() => {
  vi.resetAllMocks()
  vi.unstubAllGlobals()
})

it('中文输入法候选确认和 Shift+Enter 不会提前发出消息', async () => {
  const view = mount(ChatInput)
  const input = view.get('textarea')
  await input.setValue(' 示例 ')
  await input.trigger('keydown', { key: 'Enter', isComposing: true })
  await input.trigger('keydown', { key: 'Enter', keyCode: 229 })
  await input.trigger('keydown', { key: 'Enter', shiftKey: true })
  expect(view.emitted('send')).toBeUndefined()
  await input.trigger('keydown', { key: 'Enter' })
  expect(view.emitted('send')).toEqual([['示例', undefined]])
  expect(input.element.value).toBe('')
  view.unmount()
})

it('部分上传失败时保留文字和成功图片，移除失败项后可发送并释放所有预览', async () => {
  const revoke = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:preview'), revokeObjectURL: revoke })
  const view = mount(ChatInput)
  vi.mocked(api.post)
    .mockResolvedValueOnce({ data: { url: '/uploads/a.png' } })
    .mockRejectedValueOnce(new Error('上传中断'))
  const file = view.get('input[type=file]')
  const files = ['a', 'b'].map((n) => new File([n], n + '.png', { type: 'image/png' }))
  Object.defineProperty(file.element, 'files', { value: files })
  await file.trigger('change')
  await view.get('textarea').setValue('合成示例')
  await flushPromises()
  const send = view.get('button[title="发送"]')
  expect(send.attributes('disabled')).toBeDefined()
  await view.get('textarea').trigger('keydown', { key: 'Enter' })
  expect(view.emitted('send')).toBeUndefined()
  expect(view.text()).toContain('上传中断')
  await view.findAll('button[title="移除图片"]')[1].trigger('click')
  expect(send.attributes('disabled')).toBeUndefined()
  await send.trigger('click')
  expect(view.emitted('send')).toEqual([['合成示例', ['/uploads/a.png']]])
  expect(revoke).toHaveBeenCalledTimes(2)
  view.unmount()
})

it('推理强度默认低，仍能手选自动档，发送期间保持当前选择', async () => {
  const view = mount(ChatInput)
  const select = view.get('select[aria-label="推理强度"]')
  expect((select.element as HTMLSelectElement).value).toBe('low')
  expect(select.get('option[value="low"]').text()).toBe('低（默认）')
  expect(select.attributes('aria-description')).toContain('独立问候和简单科普直接作答')
  expect(select.get('option[value="auto"]').text()).toBe('自动')
  expect(select.get('option[value="high"]').text()).toBe('高')
  await select.setValue('auto')
  expect(select.attributes('aria-description')).toContain('简单问候和日常科普优先快速作答')
  expect(select.attributes('aria-description')).toContain('复杂问诊采用高强度推理')
  expect(select.findAll('option').map((option) => option.attributes('value'))).toEqual([
    'auto',
    'none',
    'low',
    'medium',
    'high',
    'xhigh',
  ])
  await select.setValue('none')
  expect(view.emitted('update:effort')).toEqual([['auto'], ['none']])
  await view.setProps({ streaming: true })
  expect(select.attributes('disabled')).toBeDefined()
  view.unmount()
})
