import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { flushPromises, mount, type VueWrapper } from '@vue/test-utils'
import DatasetEditor from '../DatasetEditor.vue'

const http = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))
vi.mock('../../../api/client', () => ({ default: http }))

const doc = { id: 'life_01', title: '生活方式' }
const resources = { data: { documents: [doc], max_cases: 500, max_bytes: 1024 * 1024 } }
const saved = { id: 'ds-1', name: '自定义', counts: { routing: 1, retrieval: 0, multiturn: 0 } }
let wrapper: VueWrapper
function button(text: string) {
  const result = wrapper.findAll('button').find((b) => b.text().includes(text))
  if (!result) throw Error(text)
  return result
}
async function open(baseId?: string) {
  wrapper = mount(DatasetEditor, { props: { baseId } })
  await flushPromises()
}
async function upload(name: string) {
  const input = wrapper.get('input[type=file]')
  Object.defineProperty(input.element, 'files', {
    value: [new File(['test'], name)],
    configurable: true,
  })
  await input.trigger('change')
  await flushPromises()
}
describe('管理评测题集', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    http.get.mockResolvedValueOnce(resources)
  })
  afterEach(() => wrapper?.unmount())
  it('手工添加三类题目，模式随分工生成，按标注文档保存，首轮不计分', async () => {
    await open()
    await wrapper.get('input[maxlength="60"]').setValue('自定义')
    await wrapper.get('textarea').setValue('哪些检查？')
    await button('加入题集').trigger('click')
    expect(wrapper.get('[role=alert]').text()).toContain('角色')
    const roles = wrapper.findAll('input[type=checkbox]')
    await roles[0]!.setValue(true)
    await roles[1]!.setValue(true)
    await button('加入题集').trigger('click')
    await button('知识库检索').trigger('click')
    await wrapper.get('textarea').setValue('饮食注意事项')
    await wrapper.get('select').setValue(doc.id)
    await button('加入题集').trigger('click')
    await button('多轮对话').trigger('click')
    await button('增加追问').trigger('click')
    await button('移除末轮').trigger('click')
    const fields = wrapper.findAll('textarea')
    await fields[0]!.setValue('第一轮')
    await fields[1]!.setValue('后续')
    await button('加入题集').trigger('click')
    expect(wrapper.get('[role=alert]').text()).toContain('判据')
    await fields[2]!.setValue('人员正确\n时间正确')
    await wrapper.get('input[type=checkbox]').setValue(true)
    http.post.mockResolvedValueOnce({ data: saved })
    await button('保存并选用').trigger('click')
    await flushPromises()
    const [url, body, config] = http.post.mock.calls[0]!
    expect(url).toBe('/evaluations/datasets')
    expect(body.name).toBe('自定义')
    expect(body.cases.routing[0].expected_mode).toBe('swarm')
    expect(body.cases.retrieval[0].expected_doc_ids).toEqual(['life_01'])
    expect(body.cases.multiturn[0].turns).toEqual([
      { content: '第一轮' },
      {
        content: '后续',
        require_judge: true,
        context_checks: ['人员正确', '时间正确'],
        expect_context_keywords: [],
      },
    ])
    expect(config.headers['X-MedicalMind-Evaluation']).toBe('1')
    expect(wrapper.emitted('saved')).toEqual([[saved]])
  })
  it('文件先预检后追加，拒绝重号并可撤回，支持修改和移除', async () => {
    await open()
    const parsed = {
      data: { retrieval: [{ id: 'r1', query: '检索示例', expected_doc_ids: ['life_01'] }] },
    }
    http.post.mockResolvedValue(parsed)
    await upload('test.exe')
    expect(http.post).not.toHaveBeenCalled()
    await upload('检索样本.csv')
    expect(http.post.mock.calls[0]?.[0]).toBe('/evaluations/datasets/parse?format=csv')
    expect(button('保存并选用').attributes('disabled')).toBeDefined()
    await button('加入草稿').trigger('click')
    expect(wrapper.text()).toContain('检索示例')
    await upload('再次导入.json')
    await button('加入草稿').trigger('click')
    expect(wrapper.get('[role=alert]').text()).toContain('重复')
    await button('撤回文件').trigger('click')
    await button('编辑').trigger('click')
    await wrapper.get('textarea').setValue('修订检索问题')
    await button('更新草稿').trigger('click')
    expect(wrapper.text()).toContain('修订检索问题')
    await button('移除').trigger('click')
    expect(wrapper.text()).not.toContain('修订检索问题')
    expect(wrapper.emitted('saved')).toBeUndefined()
  })
  it('编辑多轮副本时保留前文引用，载入只有旧版标注的追问', async () => {
    const turns = [
      { role: 'user', content: '背景' },
      { content: '追问', expect_refers_to: 'turn_0', context_checks: [], annotation: '引用首轮' },
    ]
    http.get.mockResolvedValueOnce({
      data: { name: '内置基准', cases: { multiturn: [{ id: 'm1', turns }] } },
    })
    await open('builtin')
    await button('编辑').trigger('click')
    const fields = wrapper.findAll('textarea')
    await fields[1]!.setValue('新追问')
    expect(fields[2]!.element.value).toBe('引用首轮')
    http.post.mockResolvedValueOnce({ data: saved })
    await button('保存并选用').trigger('click')
    await flushPromises()
    const updated = http.post.mock.calls[0]![1].cases.multiturn[0].turns
    expect(updated[0]).toEqual(turns[0])
    expect(updated[1]).toMatchObject({
      content: '新追问',
      expect_refers_to: 'turn_0',
      context_checks: ['引用首轮'],
    })
  })
  it('复制题库后上传失败保留当前草稿，不展示内部异常', async () => {
    http.get.mockResolvedValueOnce({
      data: {
        name: '内置基准',
        cases: {
          routing: [{ id: 'q0', question: '原始问题', expected_agents: ['research_agent'] }],
        },
      },
    })
    await open('builtin')
    expect(http.get).toHaveBeenLastCalledWith('/evaluations/datasets/builtin')
    http.post.mockRejectedValue(Error('PRIVATE'))
    await upload('file.json')
    expect(wrapper.text()).toContain('原始问题')
    expect(wrapper.get('[role=alert]').text()).not.toContain('PRIVATE')
    await button('保存并选用').trigger('click')
    expect(wrapper.get('[role=alert]').text()).toContain('保存失败')
    expect(wrapper.emitted('saved')).toBeUndefined()
  })
})
