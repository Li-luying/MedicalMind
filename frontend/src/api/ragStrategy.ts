import api from './client'

export type RagStrategy = 'classic' | 'adaptive'

const endpoint = '/knowledge/rag-strategy'

export async function getRagStrategy(): Promise<RagStrategy> {
  const { data } = await api.get(endpoint)
  if (data?.strategy !== 'classic' && data?.strategy !== 'adaptive') {
    throw new Error('无法识别检索策略')
  }
  return data.strategy
}

export async function setRagStrategy(strategy: RagStrategy): Promise<void> {
  const { data } = await api.put(endpoint, { strategy })
  if (data?.strategy !== strategy) throw new Error('检索策略未确认')
}
