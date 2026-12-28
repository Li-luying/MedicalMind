import type { AnswerStyle } from '../types'

export const answerStyles = { auto: '按需', concise: '简洁', detailed: '详细' } as const

export function loadStyle(userId?: string): AnswerStyle {
  if (!userId) return 'auto'
  try {
    const value = localStorage.getItem('medizj_answer_style_' + userId)
    if (value === 'concise' || value === 'detailed') return value
  } catch {
    // 隐私窗口可能禁用存储。
  }
  return 'auto'
}

export function saveStyle(userId: string | undefined, value: AnswerStyle) {
  if (!userId) return
  try {
    localStorage.setItem('medizj_answer_style_' + userId, value)
  } catch {
    // 仍然保留本次会话的选择。
  }
}
