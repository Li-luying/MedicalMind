import { beforeEach, afterEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useReportStore } from '../report'
import { useTriageStore } from '../triage'
import { useKnowledgeCenterStore } from '../knowledgeCenter'
import * as reports from '../../api/report'
import * as triage from '../../api/triage'
import * as knowledge from '../../api/knowledge'
import type { ReportResponse, TriageTaskResponse, KnowledgeDocumentPreview } from '../../types'

vi.mock('../../api/report')
vi.mock('../../api/triage')
vi.mock('../../api/tasks')
vi.mock('../../api/knowledge')

function pending<T>() {
  let resolve!: (value: T) => void
  const promise = new Promise<T>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

function report(id: string, status: ReportResponse['status'] = 'uploaded') {
  return { report_id: id, status, measurements: [] } as unknown as ReportResponse
}

function task(id: string, status = 'collecting') {
  return { task: { task_id: id, status } } as TriageTaskResponse
}

describe('健康任务页面切换', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    localStorage.clear()
    vi.resetAllMocks()
  })
  afterEach(() => vi.restoreAllMocks())

  it('只显示最后打开的报告，加载失败后不显示上一份报告', async () => {
    const store = useReportStore()
    const slow = pending<ReportResponse>()
    vi.mocked(reports.getReport)
      .mockReturnValueOnce(slow.promise)
      .mockResolvedValueOnce(report('b'))
      .mockRejectedValueOnce(new Error('已删除'))
    const first = store.load('a')
    await store.load('b')
    slow.resolve(report('a'))
    await first
    expect(store.current?.report_id).toBe('b')
    await store.load('c')
    expect(store.current).toBeNull()
    expect(store.error).toBe('已删除')
  })

  it('上传中断后可从待识别报告启动分析', async () => {
    const store = useReportStore()
    store.current = report('a')
    vi.mocked(reports.analyzeReport).mockResolvedValue(report('a', 'waiting_confirmation'))
    await store.retry()
    expect(reports.analyzeReport).toHaveBeenCalledWith('a')
    expect(store.current?.status).toBe('waiting_confirmation')
  })

  it('报告删除失败保留当前记录并显示提示', async () => {
    const store = useReportStore()
    store.current = report('a')
    vi.mocked(reports.deleteReport).mockRejectedValue(new Error('删除失败'))
    expect(await store.remove('a')).toBe(false)
    expect(store.current?.report_id).toBe('a')
    expect(store.error).toBe('删除失败')
  })

  it('切换分诊任务后慢响应不能覆盖新任务或恢复指针', async () => {
    const store = useTriageStore()
    const slow = pending<TriageTaskResponse>()
    vi.mocked(triage.getTriage).mockReturnValueOnce(slow.promise).mockResolvedValueOnce(task('b'))
    const old = store.restore('a')
    await store.restore('b')
    slow.resolve(task('a'))
    await old
    expect(store.current?.task.task_id).toBe('b')
    expect(localStorage.getItem('medizj_active_triage')).toBe('b')
  })

  it('取消或过期的分诊不能阻塞下次自动恢复', async () => {
    localStorage.setItem('medizj_active_triage', 'a')
    const store = useTriageStore()
    vi.mocked(triage.getTriage).mockResolvedValue(task('a', 'cancelled'))
    await store.restore()
    expect(store.current).toBeNull()
    expect(localStorage.getItem('medizj_active_triage')).toBeNull()
  })

  it('浏览器拒绝存储仍可以正常分诊', async () => {
    const store = useTriageStore()
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('denied')
    })
    vi.mocked(triage.createTriage).mockResolvedValue(task('a'))
    await store.start('测试')
    expect(store.current?.task.task_id).toBe('a')
    expect(store.error).toBeNull()
  })

  it('检索失败或切换检索后不保留上一次的引用', async () => {
    const store = useKnowledgeCenterStore()
    const old = pending<KnowledgeDocumentPreview>()
    vi.mocked(knowledge.getKnowledgePreview).mockReturnValueOnce(old.promise)
    store.searchId = 'a'
    const preview = store.openPreview('old')
    store.query = '新检索'
    vi.mocked(knowledge.searchKnowledge).mockRejectedValueOnce(new Error('暂不可用'))
    await store.search()
    old.resolve({ doc_id: 'old' } as KnowledgeDocumentPreview)
    await preview
    expect(store.preview).toBeNull()
    expect(store.searchId).toBe('')
    expect(store.error).toBe('暂不可用')
  })

  it('继续咨询失败时可重试', async () => {
    const store = useKnowledgeCenterStore()
    store.searchId = 'a'
    vi.mocked(knowledge.continueKnowledgeChat).mockRejectedValue(new Error('引用已失效'))
    expect(await store.continueChat('doc')).toBeFalsy()
    expect(store.error).toBe('引用已失效')
  })
})
