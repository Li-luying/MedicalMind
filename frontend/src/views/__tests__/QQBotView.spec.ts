import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import QQBotView from '../QQBotView.vue'
import * as api from '../../api/qqBot'

vi.mock('../../api/qqBot', () => ({
  getBotStatus: vi.fn(),
  configureBot: vi.fn(),
  clearBot: vi.fn(),
  startBinding: vi.fn(),
}))

const initial: api.BotStatus = {
  reply_mode: 'mention',
  revision: 0,
  app_id: '',
  group_openid: '',
  has_secret: false,
  enabled: false,
  candidate: '',
}
const saved = { ...initial, revision: 1, app_id: '12345678', has_secret: true }

async function setup(state = initial) {
  vi.mocked(api.getBotStatus).mockResolvedValueOnce(state)
  const wrapper = mount(QQBotView)
  await flushPromises()
  const button = (label: string) =>
    wrapper.findAll('button').find((b) => b.text().startsWith(label))!
  return { wrapper, button }
}

describe('管理员配置群机器人', () => {
  beforeEach(() => vi.resetAllMocks())
  afterEach(() => vi.unstubAllGlobals())

  it('区分单条接话和主动问诊，群内说明随接收模式同步', async () => {
    const { wrapper } = await setup(saved)
    expect(wrapper.text()).toContain('每次回答和结束问诊都需要 @')
    expect(wrapper.text()).toContain('管理端不提供聊天记录')
    expect(wrapper.text()).toContain('最近四轮问答')
    expect(wrapper.text()).toContain('30 分钟')
    await wrapper.get<HTMLInputElement>('input[value="natural"]').setValue()
    expect(wrapper.text()).toContain('417 开始问诊')
    expect(wrapper.text()).toContain('重复问题')
    expect(wrapper.text()).not.toContain('每次回答和结束问诊都需要 @')
    expect(api.configureBot).not.toHaveBeenCalled()
  })

  it('未指定群时无法开启，保存凭据后清空密钥', async () => {
    const { wrapper, button } = await setup()
    expect(wrapper.text()).toContain('待配置')
    expect(button('开启群回复').element.disabled).toBe(true)
    expect(button('生成绑定指令').element.disabled).toBe(true)
    expect(wrapper.text()).toContain('/api/qq-bot/webhook')
    const [id, secret] = wrapper.findAll('input')
    await id.setValue(saved.app_id)
    await secret.setValue('dummy-fixture')
    vi.mocked(api.configureBot).mockResolvedValueOnce(saved)
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(api.configureBot).toHaveBeenCalledWith({
      reply_mode: 'mention',
      app_id: saved.app_id,
      app_secret: 'dummy-fixture',
      enabled: false,
      revision: 0,
      group_openid: '',
    })
    expect(secret.element.value).toBe('')
    expect(wrapper.html()).not.toContain('dummy-fixture')
    expect(button('开启群回复').element.disabled).toBe(true)
    expect(button('生成绑定指令').element.disabled).toBe(false)
  })

  it('绑定指令仅产生候选群，必须保存并确认才开启，随后可随时暂停', async () => {
    const { wrapper, button } = await setup(saved)
    const group = 'test_group_001'
    vi.mocked(api.startBinding).mockResolvedValueOnce({
      command: '/绑定 001122aabbcc',
      expires_in: 600,
    })
    await button('生成绑定指令').trigger('click')
    await flushPromises()
    expect(wrapper.text()).toContain('/绑定 001122aabbcc')
    vi.mocked(api.getBotStatus).mockResolvedValueOnce({ ...saved, candidate: group })
    await button('读取待绑定群').trigger('click')
    await flushPromises()
    expect(wrapper.text()).not.toContain('/绑定 001122aabbcc')
    await button('使用待绑定群').trigger('click')
    expect(button('开启群回复').element.disabled).toBe(true)
    expect(api.configureBot).not.toHaveBeenCalled()
    const ready = { ...saved, revision: 2, group_openid: group }
    vi.mocked(api.configureBot).mockResolvedValueOnce(ready)
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(api.configureBot).toHaveBeenCalledWith({
      reply_mode: 'mention',
      app_id: saved.app_id,
      enabled: false,
      revision: 1,
      group_openid: group,
    })
    vi.stubGlobal('confirm', vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true))
    await button('开启群回复').trigger('click')
    expect(api.configureBot).toHaveBeenCalledTimes(1)
    vi.mocked(api.configureBot).mockResolvedValueOnce({ ...ready, enabled: true, revision: 3 })
    await button('开启群回复').trigger('click')
    await flushPromises()
    expect(api.configureBot).toHaveBeenLastCalledWith({
      reply_mode: 'mention',
      app_id: saved.app_id,
      enabled: true,
      revision: 2,
      group_openid: group,
    })
    expect(wrapper.text()).toContain('回复已开启')
    expect(wrapper.findAll('input').every((i) => i.element.disabled)).toBe(true)
    vi.mocked(api.configureBot).mockResolvedValueOnce({ ...ready, revision: 4 })
    await button('关闭群回复').trigger('click')
    await flushPromises()
    expect(api.configureBot).toHaveBeenLastCalledWith({
      reply_mode: 'mention',
      app_id: saved.app_id,
      enabled: false,
      revision: 3,
      group_openid: group,
    })
    expect(wrapper.text()).toContain('回复已关闭')
  })

  it('更换应用不能复用旧群和密钥，错误提示不展示异常里的敏感内容', async () => {
    const { wrapper, button } = await setup({ ...saved, group_openid: 'test_group_old' })
    const [id, secret] = wrapper.findAll('input')
    await id.setValue('99999999')
    expect(button('保存配置').element.disabled).toBe(true)
    await secret.setValue('dummy-test-only')
    vi.mocked(api.configureBot).mockRejectedValueOnce(new Error('dummy-test-only'))
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(api.configureBot).toHaveBeenLastCalledWith({
      reply_mode: 'mention',
      app_id: '99999999',
      enabled: false,
      revision: 1,
      group_openid: '',
      app_secret: 'dummy-test-only',
    })
    expect(wrapper.get('[role=alert]').text()).toContain('操作未完成')
    expect(wrapper.html()).not.toContain('dummy-test-only')
    expect(secret.element.value).toBe('')
  })

  it('切换活泼模式先保存，显示双事件和隐私提示，未绑定不启用', async () => {
    const { wrapper, button } = await setup(saved)
    expect(wrapper.text()).not.toContain('GROUP_MESSAGE_CREATE')
    const lively = wrapper.get<HTMLInputElement>('input[value="lively"]')
    await lively.setValue()
    expect(wrapper.text()).toContain('普通接话间隔 20 秒')
    expect(wrapper.text()).toContain('GROUP_MESSAGE_CREATE')
    expect(wrapper.text()).toContain('不保存群聊正文')
    expect(button('生成绑定指令').element.disabled).toBe(true)
    expect(api.configureBot).not.toHaveBeenCalled()
    vi.mocked(api.configureBot).mockResolvedValueOnce({
      ...saved,
      reply_mode: 'lively',
      revision: 2,
    })
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(api.configureBot).toHaveBeenCalledWith({
      reply_mode: 'lively',
      revision: 1,
      app_id: saved.app_id,
      enabled: false,
      group_openid: '',
    })
    expect(lively.element.checked).toBe(true)
    expect(button('开启群回复').element.disabled).toBe(true)
    expect(wrapper.text()).toContain('待绑定测试群')
  })

  it('自动参与模式启用前解释隐私边界，关闭时保留已选模式', async () => {
    const ready: api.BotStatus = { ...saved, reply_mode: 'natural', group_openid: 'test_group_001' }
    const { wrapper, button } = await setup(ready)
    const confirm = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true)
    vi.stubGlobal('confirm', confirm)
    await button('开启群回复').trigger('click')
    expect(confirm.mock.calls[0][0]).toContain('自然参与')
    expect(confirm.mock.calls[0][0]).toContain('只把选中回答的单条文本交给模型')
    expect(api.configureBot).not.toHaveBeenCalled()
    vi.mocked(api.configureBot).mockResolvedValueOnce({ ...ready, enabled: true, revision: 2 })
    await button('开启群回复').trigger('click')
    await flushPromises()
    expect(wrapper.get<HTMLInputElement>('input[value="lively"]').element.disabled).toBe(true)
    expect(wrapper.text()).toContain('回复已开启')
    vi.mocked(api.configureBot).mockResolvedValueOnce({ ...ready, revision: 3 })
    await button('关闭群回复').trigger('click')
    await flushPromises()
    expect(api.configureBot).toHaveBeenLastCalledWith(
      expect.objectContaining({ enabled: false, reply_mode: 'natural' }),
    )
    expect(wrapper.get<HTMLInputElement>('input[value="natural"]').element.checked).toBe(true)
  })

  it('清除配置需要确认', async () => {
    const { wrapper, button } = await setup(saved)
    vi.stubGlobal('confirm', vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true))
    vi.mocked(api.clearBot).mockResolvedValueOnce({ ...initial, revision: 2 })
    await button('清除配置').trigger('click')
    expect(api.clearBot).not.toHaveBeenCalled()
    await button('清除配置').trigger('click')
    await flushPromises()
    expect(api.clearBot).toHaveBeenCalledWith(1)
    expect(wrapper.text()).toContain('待配置')
  })
})
