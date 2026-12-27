import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'

vi.mock('../../api/auth', () => ({
  getCurrentUser: vi.fn(),
  login: vi.fn(),
  logout: vi.fn(),
}))

import * as authApi from '../../api/auth'
import { useAuthStore } from '../auth'

describe('auth store', () => {
  beforeEach(() => {
    setActivePinia(createPinia())
    vi.clearAllMocks()
  })

  it('恢复已有登录态', async () => {
    vi.mocked(authApi.getCurrentUser).mockResolvedValue({
      user_id: 'u1',
      username: 'alice',
      role: 'user',
    })
    const store = useAuthStore()

    await store.restore()

    expect(store.isAuthenticated).toBe(true)
    expect(store.user?.username).toBe('alice')
  })

  it('登录并退出后清理用户', async () => {
    vi.mocked(authApi.login).mockResolvedValue({
      user_id: 'admin-id',
      username: 'admin',
      role: 'admin',
    })
    vi.mocked(authApi.logout).mockResolvedValue()
    const store = useAuthStore()

    localStorage.setItem('medizj_active_triage', 'previous-task')
    sessionStorage.setItem('medizj_chat_context', 'previous-context')
    await store.login(' admin ', ' test password ')
    expect(authApi.login).toHaveBeenCalledWith('admin', ' test password ')
    expect(JSON.stringify(store.$state)).not.toContain('test password')
    expect(store.isAdmin).toBe(true)
    expect(localStorage.getItem('medizj_active_triage')).toBeNull()
    expect(sessionStorage.getItem('medizj_chat_context')).toBeNull()

    sessionStorage.setItem('medizj_chat_context', 'current-context')
    await store.logout()
    expect(store.user).toBeNull()
    expect(sessionStorage.getItem('medizj_chat_context')).toBeNull()
  })

  it('同时恢复只查询一次，过期请求不能在退出后重新写入账号', async () => {
    let respond!: (value: authApi.AuthUser) => void
    vi.mocked(authApi.getCurrentUser).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          respond = resolve
        }),
    )
    const store = useAuthStore()
    const pending = Promise.all([store.restore(), store.restore()])
    store.clear()
    respond({ user_id: 'stale', username: 'demo', role: 'admin' })
    await pending
    expect(authApi.getCurrentUser).toHaveBeenCalledTimes(1)
    expect(store.isAuthenticated).toBe(false)
  })

  it('退出请求失败时保留当前登录态和重试入口', async () => {
    const store = useAuthStore()
    vi.mocked(authApi.getCurrentUser).mockResolvedValueOnce({
      user_id: 'demo',
      username: 'demo',
      role: 'user',
    })
    vi.mocked(authApi.logout).mockRejectedValueOnce(new Error('offline')).mockResolvedValueOnce()
    await store.restore()
    expect(await store.logout()).toBe(false)
    expect(store.error).toContain('重试')
    expect(store.isAuthenticated).toBe(true)
    expect(await store.logout()).toBe(true)
    expect(store.isAuthenticated).toBe(false)
  })

  it.each([
    [401, '账号或密码错误'],
    [422, '账号或密码错误'],
    [429, '登录尝试过于频繁，请稍后再试'],
    [503, '暂时无法登录，请稍后再试'],
  ])('处理登录错误 %s，不将服务端内容或密码存到状态中', async (status, expected) => {
    vi.mocked(authApi.login).mockRejectedValue({
      response: { status, data: { detail: 'private' } },
    })
    const store = useAuthStore()
    expect(await store.login('bob', 'private')).toBe(false)
    expect(store.error).toBe(expected)
    expect(store.isAuthenticated).toBe(false)
    expect(store.loading).toBe(false)
    expect(JSON.stringify(store.$state)).not.toContain('private')
  })
})
