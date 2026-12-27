import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { flushPromises, mount } from '@vue/test-utils'
import { createMemoryHistory, createRouter } from 'vue-router'
import api from '../../api/client'
import LoginView from '../LoginView.vue'

vi.mock('../../api/client', () => ({ default: { post: vi.fn() } }))

const replace = vi.fn()

async function form(redirect?: string) {
  const router = createRouter({
    history: createMemoryHistory(),
    routes: [
      { path: '/login', component: LoginView },
      { path: '/reports', component: {}, meta: { requiresAuth: true } },
      { path: '/o/dashboard', component: {}, meta: { requiresAuth: true, requiresAdmin: true } },
    ],
  })
  await router.push({ path: '/login', query: { redirect } })
  const wrapper = mount(LoginView, { global: { plugins: [router] } })
  vi.stubGlobal('window', Object.create(window, { location: { value: { replace } } }))
  return wrapper
}

describe('LoginView', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.resetAllMocks()
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('必须提供账号和密码，默认隐藏密码', async () => {
    const wrapper = await form()
    const submit = wrapper.get('button[type="submit"]')
    const input = wrapper.get('input[name="password"]')
    expect(input.attributes('type')).toBe('password')
    expect(input.attributes('autocomplete')).toBe('current-password')
    await wrapper.get('input[name="username"]').setValue('alice')
    expect(submit.attributes('disabled')).toBeDefined()
    await wrapper.get('form').trigger('submit')
    expect(api.post).not.toHaveBeenCalled()
    await input.setValue('test-only')
    expect(submit.attributes('disabled')).toBeUndefined()
    await wrapper.get('button[type="button"]').trigger('click')
    expect(input.attributes('type')).toBe('text')
  })

  it.each([
    ['user', undefined, '/chat'],
    ['admin', undefined, '/o/dashboard'],
    ['user', '/o/dashboard', '/chat'],
    ['user', '/reports?tab=history', '/reports?tab=history'],
    ['user', '//outside.invalid', '/chat'],
    ['admin', '/login', '/o/dashboard'],
  ])('根据角色 %s 和原页面 %s 选择入口', async (role, redirect, target) => {
    vi.mocked(api.post).mockResolvedValue({ data: { username: 'alice', role, user_id: 'id' } })
    const wrapper = await form(redirect)
    await wrapper.get('#username').setValue('alice')
    await wrapper.get('#password').setValue(' test-only ')
    await wrapper.get('form').trigger('submit')
    await flushPromises()
    expect(api.post).toHaveBeenCalledWith('/auth/login', {
      username: 'alice',
      password: ' test-only ',
    })
    expect(replace).toHaveBeenCalledWith(target)
    expect((wrapper.get('#password').element as HTMLInputElement).value).toBe('')
  })

  it('阻止重复提交，失败后清空密码并提示', async () => {
    let fail!: (e: unknown) => void
    vi.mocked(api.post).mockImplementation(
      () =>
        new Promise((_, reject) => {
          fail = reject
        }),
    )
    const wrapper = await form()
    await wrapper.get('#username').setValue('alice')
    await wrapper.get('#password').setValue('test-only')
    await wrapper.get('form').trigger('submit')
    await wrapper.get('form').trigger('submit')
    expect(api.post).toHaveBeenCalledTimes(1)
    fail({ response: { status: 401 } })
    await flushPromises()
    expect(wrapper.get('[role="alert"]').text()).toBe('账号或密码错误')
    expect((wrapper.get('#password').element as HTMLInputElement).value).toBe('')
    expect(replace).not.toHaveBeenCalled()
  })
})
