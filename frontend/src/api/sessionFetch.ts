/** 原生流式请求与 axios 使用相同的登录过期处理。 */
export const SESSION_EXPIRED = 'medicalmind:session-expired'

export async function sessionFetch(url: string, init: RequestInit): Promise<Response> {
  const response = await fetch(url, init)
  if (response.status === 401 && !init.signal?.aborted) {
    window.dispatchEvent(new Event(SESSION_EXPIRED))
    throw new Error('登录已过期，请重新登录')
  }
  return response
}
