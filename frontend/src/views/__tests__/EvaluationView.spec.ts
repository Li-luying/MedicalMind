import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import EvaluationView from '../EvaluationView.vue'

const requests = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
vi.mock('../../api/client', () => ({ default: requests }))

const started_at = '2026-01-02T14:30:00Z'
const row = {
  run_id: 'full-1',
  kind: 'full',
  state: 'partial',
  started_at,
  replayable: true,
  scores: { routing: 0.96, retrieval: 0.933, multiturn: 1 },
}
const pending = {
  run_id: 'job-2',
  kind: 'quick',
  state: 'running',
  started_at,
  progress: { stage: 'routing', current: 1, size: 3, total: 5, done: 1 },
}
const counts = { routing: 50, retrieval: 30, multiturn: 20 }
const empty = { data: { items: [], active: null, busy: false, counts } }
const history = { data: { ...empty.data, items: [row] } }
const active = { data: { items: [pending, row], active: pending, busy: true, counts } }
const base = {
  total_cases: 50,
  threshold: 0.9,
  pass: true,
  errors: 0,
  interval: [0.85, 1],
  details: [],
}
const report = {
  run_id: row.run_id,
  created_at: started_at,
  mode: 'collect',
  complete: false,
  settings: { duration: 42, model: 'demo', judge_model: 'demo', limit: null },
  engine: { inspect_ai: 'test', ir_measures: 'test' },
  results: {
    routing: {
      ...base,
      score: 0.96,
      runs: 3,
      correct: 48,
      errors: 1,
      first_exact_accuracy: 0.9,
      consistency: 0.92,
      pass_all: 0.88,
      no_majority: 0,
      details: [
        {
          case_id: 'route_x',
          reason: 'ok',
          voted_result: { failed_runs: 1 },
          comparison: {
            expected_mode: 'single_agent',
            actual_mode: 'single_agent',
            expected_agents: ['a'],
            actual_agents: ['a'],
          },
        },
      ],
    },
    retrieval: {
      ...base,
      score: 0.9333,
      top_k: 5,
      candidate_recall: 1,
      channel_errors: 0,
      hits: 28,
      avg_mrr: 0.85,
      avg_ndcg: 0.86,
      avg_precision: 0.19,
      variants: { document_first: { recall: 0.73 }, weighted: { recall: 0.933 } },
      details: [{ case_id: 'retr_y', missing_doc_ids: ['doc'], losses: { doc: 'gate' } }],
    },
    multiturn: {
      ...base,
      score: 1,
      total_checks: 48,
      passed_checks: 48,
      skipped: 20,
      keyword_passes: 10,
      judge_calls: 39,
      disagreements: 0,
      audited: 1,
      by_dimension: { 细节召回: { passed: 10, total: 10 } },
      interval: null,
    },
  },
}
let view: VueWrapper
function button(name: string) {
  const match = view.findAll('button').find((b) => b.text().includes(name))
  if (!match) throw Error('未找到按钮 ' + name)
  return match
}

describe('管理员评测中心', () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    vi.resetAllMocks()
  })
  afterEach(() => {
    view?.unmount()
    vi.useRealTimers()
  })
  it('三项分数达标时单列生成失败，保留原始分母及题号', async () => {
    const { routing, retrieval, multiturn } = report.results
    const partial = {
      ...report,
      results: {
        routing: { ...routing, score: 0.92, correct: 92, total_cases: 100, errors: 0, details: [] },
        retrieval: { ...retrieval, score: 0.9 },
        multiturn: {
          ...multiturn,
          errors: 1,
          pass: false,
          target_met: true,
          score: 113 / 114,
          passed_checks: 113,
          total_checks: 114,
          details: [
            {
              case_id: 'mt_009',
              dimension: '跨轮整合',
              turn_results: [{ turn_index: 3, passed: false, error: 'generation_error' }],
            },
          ],
        },
      },
    }
    requests.get.mockResolvedValueOnce(history).mockResolvedValueOnce({ data: partial })
    view = mount(EvaluationView)
    await flushPromises()
    expect(view.text().match(/目标 ≥90\.0%/g)).toHaveLength(3)
    expect(view.text().match(/达到目标/g)).toHaveLength(3)
    expect(view.text()).toContain('mt_009 第 4 轮生成失败，已按未通过计分')
    expect(button('多轮上下文').text()).toContain('113 / 114 个追问')
    await button('多轮上下文').trigger('click')
    expect(view.text()).toContain('mt_009 · 第 4 轮')
  })
  it('分数低于目标时保留未达标状态并显示安全的错误说明', async () => {
    const multiturn = {
      ...report.results.multiturn,
      score: 0.89999,
      errors: 1,
      details: [
        {
          case_id: 'mt_test',
          dimension: '状态更新',
          turn_results: [
            { turn_index: 0, passed: null, error: 'generation_error', error_detail: '回答超时' },
          ],
        },
      ],
    }
    requests.get.mockResolvedValueOnce(history).mockResolvedValueOnce({
      data: { ...report, results: { multiturn } },
    })
    view = mount(EvaluationView)
    await flushPromises()
    expect(button('多轮上下文').text()).toContain('低于目标')
    expect(button('多轮上下文').text()).toContain('<90.0%')
    expect(view.text()).toContain('mt_test 第 1 轮回答超时')
    expect(view.text()).not.toContain('已按未通过计分')
  })
  it('查看诊断、真实报告下载地址和复算来源', async () => {
    requests.get
      .mockResolvedValueOnce(history)
      .mockResolvedValueOnce({ data: report })
      .mockResolvedValue(history)
    requests.post.mockResolvedValue({ data: { ...pending, kind: 'replay' } })
    view = mount(EvaluationView)
    await flushPromises()
    expect(view.text()).toContain('96.0%')
    expect(view.text()).toContain('route_x')
    expect(view.text()).toContain('1 票异常')
    expect(view.findAll('a').map((link) => link.attributes('href'))).toEqual([
      '/api/evaluations/full-1/download?format=md',
      '/api/evaluations/full-1/download?format=json',
    ])
    await button('知识库 Recall').trigger('click')
    expect(view.text()).toContain('相关度过滤')
    expect(view.text()).toContain('先去重再过滤')
    await button('多轮上下文').trigger('click')
    expect(view.text()).toContain('细节召回')
    expect(view.text()).toContain('结果可能偏高')
    expect(view.text()).toContain('首轮输出格式未单独检查')
    await button('离线复算').trigger('click')
    await flushPromises()
    expect(requests.post).toHaveBeenCalledWith(
      '/evaluations',
      { kind: 'replay', source_id: row.run_id },
      { headers: { 'X-MedicalMind-Evaluation': '1' } },
    )
  })
  it('单列格式重试及恢复情况，不把重试次数加到分母中', async () => {
    const withRecovery = {
      ...report,
      settings: { ...report.settings, answer_repair_sha256: 'abc' },
      results: {
        ...report.results,
        routing: {
          ...report.results.routing,
          format_retries: { route_x: [1, 2] },
          format_recovered: 1,
        },
        multiturn: {
          ...report.results.multiturn,
          tool_text_retries: 1,
          tool_text_recovered: 1,
          details: [
            {
              case_id: 'mt_x',
              dimension: '主体区分',
              turn_results: [
                { turn_index: 0, passed: null, tool_text_retries: 1, tool_text_recovered: 1 },
              ],
            },
          ],
        },
      },
    }
    requests.get.mockResolvedValueOnce(history).mockResolvedValueOnce({ data: withRecovery })
    view = mount(EvaluationView)
    await flushPromises()
    expect(view.text()).toContain('格式重试 2 次，恢复有效输出 1 次')
    expect(view.text()).toContain('route_x · 第 1、2 票')
    expect(view.text()).toContain('每题 3 票')
    await button('多轮上下文').trigger('click')
    expect(view.text()).toContain('mt_x · 第 1 轮 · 恢复 1 / 1')
    expect(view.text()).toContain('48 / 48 个追问')
    expect(view.text()).not.toContain('首轮输出格式未单独检查')
    await button('知识库 Recall').trigger('click')
    expect(view.text()).not.toContain('恢复正文')
  })
  it.each([
    ['快速验证', 'quick'],
    ['开始评测', 'full'],
  ])('点击%s一次启动，运行中禁止重复提交，完成后读取新报告', async (label, kind) => {
    const job = { ...pending, kind }
    requests.get
      .mockResolvedValueOnce(empty)
      .mockResolvedValueOnce({ data: { ...active.data, active: job, items: [job] } })
      .mockResolvedValueOnce({
        data: { ...history.data, items: [{ ...row, kind, run_id: job.run_id }] },
      })
      .mockResolvedValueOnce({
        data: {
          ...report,
          run_id: job.run_id,
          settings: { ...report.settings, limit: kind === 'quick' ? 1 : null },
        },
      })
    requests.post.mockResolvedValueOnce({ data: job })
    view = mount(EvaluationView)
    await flushPromises()
    expect(view.text()).toContain('暂无评测报告')
    const target = button(label)
    await Promise.all([target.trigger('click'), target.trigger('click')])
    await flushPromises()
    expect(requests.post).toHaveBeenCalledTimes(1)
    expect(requests.post.mock.calls[0]?.[1]).toEqual({ kind })
    expect(button('评测运行中').attributes('disabled')).toBeDefined()
    expect(view.find('progress').attributes('value')).toBe('1')
    await vi.advanceTimersByTimeAsync(3000)
    await flushPromises()
    expect(requests.get).toHaveBeenLastCalledWith('/evaluations/job-2')
    expect(view.text()).toContain(kind === 'quick' ? '快速验证报告' : '评测报告')
    const calls = requests.get.mock.calls.length
    await vi.advanceTimersByTimeAsync(9000)
    expect(requests.get).toHaveBeenCalledTimes(calls)
  })
  it('取消正在执行的后台任务，停止轮询并保留已有全量报告', async () => {
    requests.get
      .mockResolvedValueOnce(active)
      .mockResolvedValueOnce({ data: report })
      .mockResolvedValueOnce(history)
    requests.post.mockResolvedValue({ data: { state: 'cancelled' } })
    view = mount(EvaluationView)
    await flushPromises()
    await button('取消任务').trigger('click')
    await flushPromises()
    expect(requests.post).toHaveBeenCalledWith('/evaluations/job-2/cancel', {}, expect.any(Object))
    expect(view.text()).toContain('96.0%')
    const calls = requests.get.mock.calls.length
    await vi.advanceTimersByTimeAsync(9000)
    expect(requests.get).toHaveBeenCalledTimes(calls)
  })
  it('页面读取失败可重试，启动失败不显示虚假分数', async () => {
    requests.get.mockRejectedValueOnce(Error('内部信息')).mockResolvedValue(empty)
    requests.post.mockRejectedValueOnce(Error('内部信息'))
    view = mount(EvaluationView)
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toContain('正在重试')
    await button('刷新').trigger('click')
    await flushPromises()
    await button('开始评测').trigger('click')
    await flushPromises()
    expect(view.get('[role="alert"]').text()).toContain('未能启动任务')
    expect(view.text()).not.toContain('内部信息')
    expect(view.find('a').exists()).toBe(false)
  })
})

describe('题集选择', () => {
  it('数量随题集切换，启动传选中版本，复算只传原任务', async () => {
    vi.resetAllMocks()
    const listed = {
      data: {
        ...history.data,
        datasets: [
          { id: 'builtin', name: '内置基准', counts, sha256: '01234567' },
          {
            id: 'ds-test',
            name: '检索小样',
            counts: { routing: 0, retrieval: 2, multiturn: 0 },
            sha256: '00112233',
          },
        ],
      },
    }
    requests.get
      .mockResolvedValueOnce(listed)
      .mockResolvedValueOnce({ data: report })
      .mockResolvedValue(listed)
    requests.post.mockResolvedValue({ data: { run_id: 'j-test' } })
    view = mount(EvaluationView)
    await flushPromises()
    await view.get('#evaluation-dataset').setValue('ds-test')
    expect(view.text()).toContain('共 2 个用例')
    expect(view.text()).toContain('其他题集的历史报告')
    await button('开始评测').trigger('click')
    await flushPromises()
    expect(requests.post.mock.calls[0]?.[1]).toEqual({ kind: 'full', dataset_id: 'ds-test' })
    await button('离线复算').trigger('click')
    await flushPromises()
    expect(requests.post.mock.calls[1]?.[1]).toEqual({ kind: 'replay', source_id: 'full-1' })
    view.unmount()
  })
})
