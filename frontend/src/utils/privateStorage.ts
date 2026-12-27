// 部分内置浏览器会禁用存储。失败时仍允许用户完成当前页面的操作。
export function localTask(id?: string | null) {
  try {
    const key = 'medizj_active_triage'
    if (id === undefined) return localStorage.getItem(key)
    if (id) localStorage.setItem(key, id)
    else localStorage.removeItem(key)
  } catch {
    // 仅影响刷新后自动恢复任务。
  }
  return null
}

const contextKey = 'medizj_chat_context'
let pending: Record<string, unknown> | undefined

export function stageContext(value?: Record<string, unknown>) {
  pending = value
  try {
    if (value) sessionStorage.setItem(contextKey, JSON.stringify(value))
    else sessionStorage.removeItem(contextKey)
  } catch {
    // 存储不可用时仅在当前标签页内传递。
  }
}

export function consumeContext() {
  try {
    const value = pending ?? JSON.parse(sessionStorage.getItem(contextKey) || 'null')
    if (value && typeof value === 'object' && !Array.isArray(value))
      return value as Record<string, unknown>
  } catch {
    // 忽略损坏的旧草稿，输入区仍可正常发送。
  } finally {
    stageContext()
  }
  return undefined
}
