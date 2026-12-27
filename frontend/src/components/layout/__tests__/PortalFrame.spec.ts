import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { createMemoryHistory, createRouter } from 'vue-router'
import { nextTick } from 'vue'
import CLayout from '../CLayout.vue'
import OLayout from '../OLayout.vue'
import ChatView from '../../../views/ChatView.vue'

function visualViewport() {
  return Object.assign(new window.EventTarget(), { height: 690, offsetTop: 0, scale: 1 })
}

async function page(backend = false) {
  const path = backend ? '/o/chat' : '/chat'
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      {
        path,
        name: backend ? 'OChat' : 'Chat',
        component: ChatView,
        meta: { portal: backend ? 'o' : 'c' },
      },
      { path: '/:pathMatch(.*)*', component: { template: '<div />' } },
    ],
  })
  await router.push(path)
  return mount(backend ? OLayout : CLayout, { global: { plugins: [createPinia(), router] } })
}

describe('移动端问诊区域', () => {
  const desktop = Object.assign(new window.EventTarget(), { matches: false })
  let screen: ReturnType<typeof visualViewport>
  beforeEach(() => {
    desktop.matches = false
    screen = visualViewport()
    vi.stubGlobal('innerHeight', 690)
    vi.stubGlobal('visualViewport', screen)
    vi.stubGlobal('matchMedia', () => desktop)
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('底部导航排在主内容下方，随键盘收放和视窗偏移调整，并移除事件监听', async () => {
    const removeListener = vi.spyOn(screen, 'removeEventListener')
    const view = await page()
    const nav = 'nav[aria-label="用户端主导航"]'
    const frame = view.get('[data-portal="c"]').element as HTMLElement
    const main = view.get('main')
    expect(main.element.nextElementSibling).toBe(view.get(nav).element)
    expect(view.get(nav).classes()).not.toContain('fixed')
    expect(main.find('textarea').exists()).toBe(true)
    screen.height = 310
    screen.offsetTop = 40
    screen.dispatchEvent(new Event('resize'))
    await nextTick()
    expect(frame.style.height).toBe('310px')
    expect(frame.style.top).toBe('40px')
    expect(view.find(nav).exists()).toBe(false)
    screen.offsetTop = 70
    screen.dispatchEvent(new Event('scroll'))
    await nextTick()
    expect(frame.style.top).toBe('70px')
    screen.height = 690
    screen.offsetTop = 0
    screen.dispatchEvent(new Event('resize'))
    await nextTick()
    expect(frame.style.height).toBe('')
    expect(view.get(nav).findAll('a')).toHaveLength(5)
    view.unmount()
    expect(removeListener).toHaveBeenCalledWith('resize', expect.any(Function))
    expect(removeListener).toHaveBeenCalledWith('scroll', expect.any(Function))
  })

  it('缩放页面和无 visualViewport 时不错误隐藏导航', async () => {
    screen.scale = 2
    screen.height = 345
    const view = await page()
    expect(view.find('nav[aria-label="用户端主导航"]').exists()).toBe(true)
    expect((view.element as HTMLElement).style.height).toBe('')
    view.unmount()
    vi.stubGlobal('visualViewport', undefined)
    const legacy = await page()
    expect(legacy.find('textarea').exists()).toBe(true)
    expect(legacy.find('nav[aria-label="用户端主导航"]').exists()).toBe(true)
    legacy.unmount()
  })

  it('新建会话会关闭手机菜单并清空原先的草稿', async () => {
    const view = await page()
    const dialog = view.get('dialog').element
    // jsdom 不实现原生模态层，单测只模拟浏览器对 open 属性的切换。
    Object.assign(dialog, {
      showModal: () => dialog.setAttribute('open', ''),
      close: () => dialog.removeAttribute('open'),
    })
    await view.get('textarea').setValue('上一条会话的内容')
    await view.get('button[aria-label="打开导航菜单"]').trigger('click')
    await nextTick()
    expect(dialog.hasAttribute('open')).toBe(true)
    const create = view.findAll('dialog button').find((b) => b.text().includes('新建会话'))
    await create!.trigger('click')
    await flushPromises()
    expect(dialog.hasAttribute('open')).toBe(false)
    expect(view.get('textarea').element.value).toBe('')
    view.unmount()
  })

  it('运营端在窄屏折叠侧栏，切回桌面恢复常驻侧栏', async () => {
    const view = await page(true)
    expect(view.find('dialog aside').exists()).toBe(true)
    expect(view.find('nav[aria-label="用户端主导航"]').exists()).toBe(false)
    desktop.matches = true
    desktop.dispatchEvent(new Event('change'))
    await nextTick()
    expect(view.find('dialog').exists()).toBe(false)
    expect(view.find('aside').exists()).toBe(true)
    expect(view.findAll('textarea')).toHaveLength(1)
    view.unmount()
  })
})
