import api from './client'
import type { AnswerStyle } from '../types'
import type { ReasoningEffort } from '../utils/reasoningEffort'

export interface ChatRequest {
  question: string
  reasoning_effort?: ReasoningEffort
  answer_style?: AnswerStyle
  session_id?: string
  context?: Record<string, unknown>
}

export interface ChatResponse {
  answer: string
  suggestions: string[]
  session_id: string
  swarm_enabled: boolean
  agents_involved: string[]
  subtasks_completed: number
  total_time: number
  swarm_metadata: Record<string, unknown>
  timeout_occurred: boolean
}

export async function sendChat(request: ChatRequest): Promise<ChatResponse> {
  const { data } = await api.post<ChatResponse>('/chat', request)
  return data
}

export async function getChatHistory(sessionId: string) {
  const { data } = await api.get(`/chat/history/${sessionId}`)
  return data
}
