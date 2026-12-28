import { afterEach, describe, expect, it, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { nextTick } from 'vue'
import type { ChatMessage } from '../../../types'
import { describeProgress } from '../../../utils/chatProgress'
import ThinkingProgress from '../ThinkingProgress.vue'

function assistant(overrides: Partial<ChatMessage> = {}): ChatMessage {
  return {
    id: 'turn',
    role: 'assistant',
    timestamp: '',
    content: '',
    isStreaming: true,
    thinkingSteps: ['整理回答'],
    ...overrides,
  }
}

afterEach(() => vi.useRealTimers())

describe('用户可见的思考摘要', () => {
  it('先展示理解提示，在正文到达时自动折叠，可以重新展开', async () => {
    const wrapper = mount(ThinkingProgress, {
      props: { message: assistant({ thinkingSteps: [] }) },
    })
    const button = wrapper.get('button')
    expect(button.attributes('aria-expanded')).toBe('true')
    expect(wrapper.text()).toContain('正在理解你的问题')
    await wrapper.setProps({ message: assistant() })
    expect(wrapper.get('li').text()).toBe('整理回答')
    await wrapper.setProps({ message: assistant({ content: '首句' }) })
    expect(button.text()).toContain('思考过程')
    expect(button.attributes('aria-expanded')).toBe('false')
    await button.trigger('click')
    await wrapper.setProps({
      message: assistant({
        content: '最终回答',
        isStreaming: false,
        metadata: { timeToFirstToken: 2.43, agentsInvolved: [], swarmEnabled: false },
      }),
    })
    expect(button.attributes('aria-expanded')).toBe('true')
    expect(button.text()).toContain('2.4 秒')
    expect(wrapper.get('ol').attributes('id')).toBe(button.attributes('aria-controls'))
    wrapper.unmount()
  })

  it('填写问卷时停表，恢复后只累计实际生成时间，卸载时清理定时器', async () => {
    vi.useFakeTimers()
    const wrapper = mount(ThinkingProgress, { props: { message: assistant() } })
    vi.advanceTimersByTime(1200)
    await nextTick()
    expect(wrapper.text()).toContain('1.2 秒')
    await wrapper.setProps({
      message: assistant({ questionnaire: { questionnaire_id: 'form', questions: [] } }),
    })
    vi.advanceTimersByTime(30000)
    expect(wrapper.text()).toContain('等待补充信息')
    expect(wrapper.text()).toContain('1.2 秒')
    await wrapper.setProps({ message: assistant() })
    vi.advanceTimersByTime(1000)
    await nextTick()
    expect(wrapper.text()).toContain('2.2 秒')
    await wrapper.get('button').trigger('click')
    await wrapper.setProps({ message: assistant({ thinkingSteps: ['新的步骤'] }) })
    expect(wrapper.get('button').attributes('aria-expanded')).toBe('false')
    wrapper.unmount()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('回放默认收起，断流不会显示成正在生成', () => {
    const wrapper = mount(ThinkingProgress, {
      props: { message: assistant({ isStreaming: false, interrupted: true }) },
    })
    expect(wrapper.text()).toContain('回答已中断')
    expect(wrapper.get('button').attributes('aria-expanded')).toBe('false')
  })

  it('只解释已知标识与有效数字，不渲染原始字段或声称空检索命中', () => {
    expect(describeProgress({ stage: 'searched', count: 0 })).toContain('没有匹配')
    expect(describeProgress({ stage: 'searched', count: 2 })).toContain('2 条')
    expect(describeProgress({ stage: 'searched', count: '冒充结果' })).not.toContain('冒充结果')
    expect(describeProgress({ stage: 'clarify', count: 2 })).toContain('第 2 轮')
    expect(describeProgress({ stage: '不可信', content: '内部信息' })).toBeUndefined()
    expect(describeProgress({ stage: 'constructor' })).toBeUndefined()
    expect(describeProgress()).toBeUndefined()
  })
})

it('长等待说明可以先写追问，复核后才展示正文，问卷和历史不显示等待提示', async () => {
  vi.useFakeTimers()
  const wrapper = mount(ThinkingProgress, { props: { message: assistant() } })
  expect(wrapper.find('[role="status"]').exists()).toBe(false)
  await vi.advanceTimersByTimeAsync(8200)
  expect(wrapper.get('[role="status"]').text()).toContain('先写下追问')
  await wrapper.setProps({ message: assistant({ verifying: true }) })
  expect(wrapper.get('[role="status"]').text()).toContain('核对完成')
  await wrapper.setProps({
    message: assistant({ questionnaire: { questionnaire_id: 'form', questions: [] } }),
  })
  expect(wrapper.find('[role="status"]').exists()).toBe(false)
  await wrapper.setProps({ message: assistant({ content: '正文', isStreaming: false }) })
  expect(wrapper.find('[role="status"]').exists()).toBe(false)
  wrapper.unmount()
})
