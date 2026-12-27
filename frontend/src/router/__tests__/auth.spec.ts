import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import router from '../index'
import { useAuthStore } from '../../stores/auth'
import { getCurrentUser } from '../../api/auth'

vi.mock('../../api/auth', () => ({ getCurrentUser: vi.fn() }))

describe('身份与页面权限', () => {
  beforeEach(async () => {
    setActivePinia(createPinia())
    vi.mocked(getCurrentUser).mockRejectedValue({ response: { status: 401 } })
    await router.push('/login')
    await useAuthStore().restore()
  })

  it('未登录的首页访问会打开登录表单，保留深层页面的站内路径', async () => {
    await router.push('/')
    expect(router.currentRoute.value.fullPath).toBe('/login')
    await router.push('/o/dashboard')
    expect(router.currentRoute.value.name).toBe('Login')
    expect(router.currentRoute.value.query.redirect).toBe('/o/dashboard')
    await router.push('/o/evaluations')
    expect(router.currentRoute.value.name).toBe('Login')
    expect(router.currentRoute.value.query.redirect).toBe('/o/evaluations')
  })

  it('普通用户不能通过后台地址进入运营端', async () => {
    useAuthStore().user = { user_id: 'id', username: 'alice', role: 'user' }
    await router.push('/o/dashboard')
    expect(router.currentRoute.value.fullPath).toBe('/chat')
    await router.push('/o/evaluations')
    expect(router.currentRoute.value.fullPath).toBe('/chat')
  })

  it('管理员在首页默认进入仪表盘，也能访问问诊页', async () => {
    useAuthStore().user = { user_id: 'id', username: 'operator', role: 'admin' }
    await router.push('/')
    expect(router.currentRoute.value.fullPath).toBe('/o/dashboard')
    await router.push('/o/evaluations')
    expect(router.currentRoute.value.name).toBe('Evaluations')
    await router.push('/chat')
    expect(router.currentRoute.value.fullPath).toBe('/chat')
  })
})
