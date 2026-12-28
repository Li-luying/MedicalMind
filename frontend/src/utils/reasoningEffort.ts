export const DEFAULT_EFFORT = 'low'

export const effortOptions = [
  {
    value: 'auto',
    label: '自动',
    hint: '简单问候和日常科普优先快速作答，复杂问诊采用高强度推理',
  },
  { value: 'none', label: '关闭', hint: '直接作答' },
  {
    value: DEFAULT_EFFORT,
    label: '低',
    hint: '独立问候和简单科普直接作答，其他问题使用低强度推理',
  },
  { value: 'medium', label: '中', hint: '平衡速度与细节' },
  { value: 'high', label: '高', hint: '适合综合分析' },
  { value: 'xhigh', label: '极高', hint: '适合复杂问题，可能等待更久' },
] as const

export type ReasoningEffort = (typeof effortOptions)[number]['value']

function preferenceKey(userId: string) {
  return `medizj_reasoning_effort_${userId}`
}

export function loadEffort(userId?: string): ReasoningEffort {
  if (!userId) return DEFAULT_EFFORT
  try {
    const value = localStorage.getItem(preferenceKey(userId))
    return effortOptions.find((item) => item.value === value)?.value ?? DEFAULT_EFFORT
  } catch {
    return DEFAULT_EFFORT
  }
}

export function saveEffort(userId: string | undefined, value: ReasoningEffort) {
  if (!userId) return
  try {
    localStorage.setItem(preferenceKey(userId), value)
  } catch {
    // 部分内置浏览器禁用持久化时，本次会话内仍能切换。
  }
}
