import type { SessionItem } from '../types'
import api from './client'

export async function getSessions(limit: number = 50, offset: number = 0) {
  const { data } = await api.get<{ sessions: SessionItem[] }>('/sessions', {
    params: { limit, offset },
  })
  return data.sessions
}

export async function getSessionDetail(
  sessionId: string,
  options?: { timeout: number; signal: AbortSignal },
) {
  const { data } = await api.get(`/sessions/${sessionId}`, options)
  return data
}

export async function deleteSession(sessionId: string) {
  await api.delete(`/sessions/${sessionId}`)
}
