import { it, vi, expect } from 'vitest'
import { createPinia } from 'pinia'
import { mount, flushPromises } from '@vue/test-utils'
import DashboardView from '../DashboardView.vue'
import api from '../../api/client'

vi.mock('../../api/client', () => ({ default: { get: vi.fn() } }))

it('仪表盘可重试，缺失统计用占位符，不影响已有的零值', async () => {
  vi.mocked(api.get)
    .mockRejectedValueOnce(new Error('暂时故障'))
    .mockResolvedValueOnce({
      data: {
        health_task_stats: { total: 10, completion_rate: 0, knowledge_empty_rate: 0.5 },
        agents_usage: {},
        recent_sessions: [],
        total_sessions: 230,
        knowledge_base_size: null,
      },
    })
  const view = mount(DashboardView, { global: { plugins: [createPinia()] } })
  await flushPromises()
  expect(view.text()).toContain('暂时故障')
  await view.get('button').trigger('click')
  await flushPromises()
  expect(view.text()).not.toMatch(/NaN|undefined|null/)
  for (const label of ['230', '—', '暂不可用', '0.0%', '50.0%'])
    expect(view.text()).toContain(label)
  view.unmount()
})
