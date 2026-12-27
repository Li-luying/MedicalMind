import { it, vi, expect } from 'vitest'
import { SESSION_EXPIRED, sessionFetch } from '../sessionFetch'

it('流式请求只有当前有效请求收到 401 时通知登录失效', async () => {
  const expired = vi.fn()
  window.addEventListener(SESSION_EXPIRED, expired)
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValueOnce({ status: 403 }).mockResolvedValue({ status: 401 }),
  )
  try {
    await sessionFetch('/api/test', {})
    await sessionFetch('/api/test', { signal: AbortSignal.abort() })
    expect(expired).not.toHaveBeenCalled()
    await expect(sessionFetch('/api/test', {})).rejects.toThrow('重新登录')
    expect(expired).toHaveBeenCalledTimes(1)
  } finally {
    vi.unstubAllGlobals()
    window.removeEventListener(SESSION_EXPIRED, expired)
  }
})
