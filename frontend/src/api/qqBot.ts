import api from './client'

export type ReplyMode = 'mention' | 'natural' | 'lively'

export interface BotStatus {
  reply_mode: ReplyMode
  revision: number
  app_id: string
  has_secret: boolean
  enabled: boolean
  group_openid: string
  candidate: string
}

export type BotUpdate = Omit<BotStatus, 'has_secret' | 'candidate'> & { app_secret?: string }

const headers = { 'X-MedicalMind-Action': 'qq-bot' }

export async function getBotStatus() {
  return (await api.get<BotStatus>('/qq-bot/config')).data
}

export async function configureBot(update: BotUpdate) {
  return (await api.put<BotStatus>('/qq-bot/config', update, { headers })).data
}

export async function clearBot(revision: number) {
  return (await api.delete<BotStatus>('/qq-bot/config', { headers, params: { revision } })).data
}

export async function startBinding(revision: number) {
  return (
    await api.post<{ command: string; expires_in: number }>('/qq-bot/binding', null, {
      headers,
      params: { revision },
    })
  ).data
}
