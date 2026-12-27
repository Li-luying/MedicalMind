import { defineStore } from 'pinia'
import { ref, watch } from 'vue'
import { useAuthStore } from './auth'
import { loadEffort, saveEffort } from '../utils/reasoningEffort'
import type { ChatMessage, SessionTurn } from '../types'
import { sessionFetch } from '../api/sessionFetch'
import { useSSE } from '../composables/useSSE'
import { getSessionDetail } from '../api/session'
import { createEventAggregator } from '../utils/eventAggregator'
import { describeProgress } from '../utils/chatProgress'

let msgIdCounter = 0
function genId() {
  return `msg-${Date.now()}-${++msgIdCounter}`
}

export const useChatStore = defineStore('chat', () => {
  // 聊天模块仅在登录后按需加载。身份过期时立即清除当前对话和网络请求。
  const auth = useAuthStore()
  const effort = ref(loadEffort(auth.user?.user_id))
  watch(effort, (value) => saveEffort(auth.user?.user_id, value), { flush: 'sync' })
  watch(
    () => auth.user?.user_id,
    (current, previous) => {
      if (previous && current !== previous) clearChat()
      effort.value = loadEffort(current)
    },
    { flush: 'sync' },
  )
  const sessionId = ref<string | null>(null)
  const sessionTitle = ref<string | null>(null)
  const messages = ref<ChatMessage[]>([])
  const isStreaming = ref(false)
  const loadingHistory = ref(false)
  // 切换或清空会话后，旧请求不得再修改当前页面。
  let revision = 0
  const error = ref<string | null>(null)
  // 问卷等待（用户填写时间）不计入延迟指标：问卷送达时开窗，提交/取消时结算
  let clarifyWaitMs = 0
  let clarifyWaitBeganAt: number | null = null

  function settleClarifyWait() {
    if (clarifyWaitBeganAt !== null) {
      clarifyWaitMs += performance.now() - clarifyWaitBeganAt
      clarifyWaitBeganAt = null
    }
  }

  const { connect, disconnect } = useSSE()

  async function sendMessage(
    question: string,
    images?: string[],
    context?: Record<string, unknown>,
  ) {
    if (loadingHistory.value || isStreaming.value || (!question.trim() && !images?.length)) return
    const requestRevision = ++revision

    error.value = null

    // 添加用户消息
    const userMsg: ChatMessage = {
      id: genId(),
      role: 'user',
      content: question,
      images: images || [],
      timestamp: new Date().toISOString(),
    }
    messages.value.push(userMsg)

    // 创建 assistant 占位消息
    const assistantMsg: ChatMessage = {
      id: genId(),
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString(),
      isStreaming: true,
      agentEvents: [],
      thinkingBlocks: [],
      thinkingSteps: [],
      suggestions: [],
    }
    messages.value.push(assistantMsg)

    function fail(message: string) {
      if (requestRevision !== revision) return
      error.value = message
      const msg = messages.value.find((m) => m.id === assistantMsg.id)
      if (msg) {
        msg.questionnaire = undefined
        msg.interrupted = true
        msg.content = msg.content ? msg.content + '\n\n（' + message + '）' : message
        msg.isStreaming = false
      }
      isStreaming.value = false
    }

    let isDone = false
    isStreaming.value = true
    const requestStartedAt = performance.now()
    clarifyWaitMs = 0
    clarifyWaitBeganAt = null
    let firstTokenAt: number | null = null
    let synthesizeStartedAt: number | null = null

    // 实时流使用 eventAggregator 收集事件
    const aggregator = createEventAggregator(true)

    try {
      await connect(
        '/api/chat/stream',
        {
          question,
          reasoning_effort: effort.value,
          session_id: sessionId.value,
          images: images?.length ? images : undefined,
          context,
        },
        {
          onStart(data) {
            if (requestRevision !== revision) return
            sessionId.value = data.session_id
          },
          onIntentClassified(data) {
            aggregator.consume('intent_classified', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) msg.thinkingBlocks = [...snapshot.thinkingBlocks]
          },
          onTaskDecomposed(data) {
            aggregator.consume('task_decomposed', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.agentEvents = [...snapshot.agentEvents]
              msg.delegations = [...snapshot.delegations]
            }
          },
          onAgentStart(data) {
            aggregator.consume('agent_start', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.agentEvents = [...snapshot.agentEvents]
            }
          },
          onAgentComplete(data) {
            aggregator.consume('agent_complete', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.agentEvents = [...snapshot.agentEvents]
            }
          },
          onThinkingProgress(data) {
            if (isDone || requestRevision !== revision) return
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg && data.stage === 'chat') msg.isGeneral = true
            const step = describeProgress(data)
            if (step && msg?.thinkingSteps && !msg.thinkingSteps.includes(step)) {
              msg.thinkingSteps.push(step)
            }
          },
          onAgentThinking(data) {
            const event = data as Record<string, unknown>
            const detail = (event.data as Record<string, unknown>) || event
            if (
              detail.phase === 'synthesize' &&
              detail.status === 'running' &&
              synthesizeStartedAt === null &&
              firstTokenAt === null
            ) {
              synthesizeStartedAt = performance.now()
            }
            aggregator.consume('agent_thinking', event)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.thinkingBlocks = [...snapshot.thinkingBlocks]
            }
          },
          onAgentToolStep(data) {
            aggregator.consume('agent_tool_step', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.thinkingBlocks = [...snapshot.thinkingBlocks]
            }
          },
          onAgentThinkingDone(data) {
            aggregator.consume('agent_thinking_done', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              msg.thinkingBlocks = [...snapshot.thinkingBlocks]
            }
          },
          onAgentContentDelta(data) {
            if (isDone || requestRevision !== revision || data.data?.is_final === false) return
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              const token = data.data?.token || ''
              const isFinal = data.data?.is_final === true
              if (token && firstTokenAt === null) {
                firstTokenAt = performance.now()
              }
              if (token && isFinal && synthesizeStartedAt !== null) {
                aggregator.markSynthesizeFirstToken(
                  (performance.now() - synthesizeStartedAt) / 1000,
                )
                const snapshot = aggregator.getSnapshot()
                msg.thinkingBlocks = [...snapshot.thinkingBlocks]
                synthesizeStartedAt = null
              }
              msg.content = (msg.content || '') + token
            }
          },
          onAgentQuestionnaire(data) {
            if (isDone) return
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              const d = data.data || data
              // 同 id 问卷已渲染则不覆盖（防 resume 重放重复事件）；新 id 自然覆盖旧问卷
              if (msg.questionnaire?.questionnaire_id === (d.questionnaire_id as string)) return
              // 开窗：此后到提交/取消之间是用户填写时间
              clarifyWaitBeganAt = performance.now()
              msg.questionnaire = {
                questionnaire_id: d.questionnaire_id as string,
                questions: (d.questionnaire_data?.questions || []) as never[],
              }
              msg.questionnaireError = undefined
            }
          },
          onAgentQuestionnaireCancelled(data) {
            const d = ((data as Record<string, unknown>).data || data) as Record<string, unknown>
            const qid = d.questionnaire_id as string
            settleClarifyWait()
            if (qid) {
              const msg = messages.value.find((m) => m.questionnaire?.questionnaire_id === qid)
              if (msg) msg.questionnaire = undefined
            }
          },
          onSuggestions(data) {
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) msg.suggestions = data.suggestions
          },
          onDone(data) {
            if (isDone || requestRevision !== revision) return
            isDone = true
            const msg = messages.value.find((m) => m.id === assistantMsg.id)
            if (msg) {
              // Some responses only provide the complete answer in `done`.
              // Use its arrival as a conservative TTFT fallback in that case.
              if (firstTokenAt === null && data.answer) {
                firstTokenAt = performance.now()
              }
              const clientTtft =
                firstTokenAt === null
                  ? undefined
                  : Math.max(0, firstTokenAt - requestStartedAt - clarifyWaitMs) / 1000
              // 优先使用后端权威的首 token 用时（秒），客户端测量仅作兜底
              const timeToFirstToken =
                data.time_to_first_token != null ? data.time_to_first_token : clientTtft
              msg.questionnaire = undefined
              msg.citations = data.citations || []
              msg.assistantMessageId = data.assistant_message_id
              msg.traceId = data.trace_id
              msg.metadata = {
                swarmEnabled: data.swarm_enabled ?? false,
                agentsInvolved: data.agents_involved || [],
                timeToFirstToken,
                totalTime: data.total_time,
                usage: data.usage,
                performanceMetrics: data.performance_metrics
                  ? {
                      parallelEfficiency: data.performance_metrics.parallel_efficiency || 0,
                      informationCoverage: data.performance_metrics.information_coverage || 0,
                      redundancy: data.performance_metrics.redundancy || 0,
                    }
                  : undefined,
              }
              // 兜底：折叠所有 thinking 块
              if (msg.thinkingBlocks) {
                msg.thinkingBlocks.forEach((b) => {
                  b.isCollapsed = true
                })
              }

              // 已收到权威正文时一次校正并解锁输入，无需再次模拟打字。
              msg.content = data.answer || msg.content
              msg.isStreaming = false
            }
            isStreaming.value = false
          },
          onError(data) {
            fail(data.error || '问诊服务暂不可用，请稍后重试。')
          },
          onStreamEnd() {
            fail('回答中断，未收到完整内容，请重试。')
          },
        },
      )
    } catch (e: unknown) {
      if (isDone || (e instanceof Error && e.name === 'AbortError')) return
      fail(e instanceof Error && !(e instanceof TypeError) ? e.message : '网络连接中断，请重试。')
    }
  }

  /** 从持久化的 SSE 事件列表重建 UI 状态 */
  function reconstructFromEvents(
    rawEvents: Array<{ event: string; data: Record<string, unknown> }>,
  ) {
    const SKIP_EVENT_TYPES = new Set([
      'agent_content_delta',
      'start',
      'done',
      'error',
      'suggestions',
    ])

    const aggregator = createEventAggregator(false)
    const thinkingSteps = new Set<string>()
    let isGeneral = false

    for (const item of rawEvents) {
      const eventType = item.event || ''
      if (SKIP_EVENT_TYPES.has(eventType)) continue
      if (eventType === 'thinking_progress') {
        if (item.data?.stage === 'chat') isGeneral = true
        const step = describeProgress(item.data)
        if (step) thinkingSteps.add(step)
      } else {
        aggregator.consume(eventType, item.data || {})
      }
    }

    aggregator.finalize()
    return { ...aggregator.getSnapshot(), thinkingSteps: [...thinkingSteps], isGeneral }
  }

  async function loadHistory(sid: string) {
    clearChat()
    const requestRevision = revision
    loadingHistory.value = true
    try {
      const detail = await getSessionDetail(sid)
      if (requestRevision !== revision) return
      if (!detail || detail.session_id !== sid) throw new Error('会话不可用')

      sessionId.value = sid
      sessionTitle.value = detail.question || detail.turns?.[0]?.user_message?.content || null

      if (detail.turns && detail.turns.length > 0) {
        for (const turn of detail.turns as SessionTurn[]) {
          if (turn.user_message?.content || turn.user_message?.images?.length) {
            messages.value.push({
              id: genId(),
              role: 'user',
              content: turn.user_message.content || '',
              images: turn.user_message.images || [],
              timestamp: turn.user_message.timestamp || new Date().toISOString(),
            })
          }
          if (turn.assistant_message?.content) {
            const rawEvents = (turn.assistant_message.agent_events || []) as Array<{
              event: string
              data: Record<string, unknown>
            }>
            const { agentEvents, thinkingBlocks, thinkingSteps, isGeneral, delegations } =
              reconstructFromEvents(rawEvents)
            const am = turn.assistant_message as Record<string, unknown>
            messages.value.push({
              id: genId(),
              role: 'assistant',
              content: am.content as string,
              assistantMessageId: am.assistant_message_id as string,
              traceId: am.trace_id as string,
              timestamp: (am.timestamp as string) || new Date().toISOString(),
              isStreaming: false,
              suggestions: (am.suggestions as string[]) || [],
              citations: (am.citations as ChatMessage['citations']) || [],
              agentEvents,
              thinkingBlocks,
              thinkingSteps,
              isGeneral,
              delegations,
              metadata: {
                swarmEnabled: am.mode === 'swarm',
                agentsInvolved: (am.agents_involved as string[]) || [],
                totalTime: am.total_time as number,
                timeToFirstToken: am.time_to_first_token as number | undefined,
                subtasksCompleted: am.subtasks_completed as number,
                usage: { total_tokens: turn.assistant_message.total_tokens ?? 0 },
                performanceMetrics: {
                  parallelEfficiency: (detail.parallel_efficiency as number) || 0,
                  informationCoverage: (detail.information_coverage as number) || 0,
                  redundancy: (detail.redundancy as number) || 0,
                },
              },
            })
          }
        }
      } else {
        // 旧版单轮会话兼容逻辑
        if (detail.question) {
          messages.value.push({
            id: genId(),
            role: 'user',
            content: detail.question as string,
            timestamp: (detail.created_at as string) || new Date().toISOString(),
          })
        }
        if (detail.answer) {
          const rawEvents =
            (detail.agent_events as Array<{ event: string; data: Record<string, unknown> }>) || []
          const { agentEvents, thinkingBlocks, thinkingSteps, isGeneral } =
            reconstructFromEvents(rawEvents)

          messages.value.push({
            id: genId(),
            role: 'assistant',
            content: detail.answer as string,
            timestamp: (detail.created_at as string) || new Date().toISOString(),
            isStreaming: false,
            suggestions: (detail.suggestions as string[]) || [],
            agentEvents,
            thinkingBlocks,
            thinkingSteps,
            isGeneral,
            metadata: {
              swarmEnabled: detail.mode === 'swarm',
              agentsInvolved: (detail.agents_involved as string[]) || [],
              totalTime: detail.total_time as number,
              timeToFirstToken: detail.time_to_first_token as number | undefined,
              subtasksCompleted: detail.subtasks_completed as number,
              usage: { total_tokens: (detail.total_tokens as number) || 0 },
              performanceMetrics: {
                parallelEfficiency: (detail.parallel_efficiency as number) || 0,
                informationCoverage: (detail.information_coverage as number) || 0,
                redundancy: (detail.redundancy as number) || 0,
              },
            },
          })
        }
      }
    } catch {
      if (requestRevision !== revision) return
      sessionId.value = null
      sessionTitle.value = null
      messages.value = []
      error.value = '加载历史会话失败，请检查网络或重新选择会话。'
    } finally {
      if (requestRevision === revision) loadingHistory.value = false
    }
  }

  function clearChat() {
    revision++
    loadingHistory.value = false
    clarifyWaitBeganAt = null
    clarifyWaitMs = 0
    messages.value = []
    sessionId.value = null
    sessionTitle.value = null
    error.value = null
    disconnect()
    isStreaming.value = false
  }

  async function submitAnswers(questionnaireId: string, answers: Record<string, unknown>) {
    const msg = messages.value.find((m) => m.questionnaire?.questionnaire_id === questionnaireId)
    if (!msg || !sessionId.value || !questionnaireId) return
    const requestRevision = revision
    msg.questionnaireError = undefined
    error.value = null
    // 结算填写窗口：提交动作发出即视为用户输入结束
    settleClarifyWait()
    try {
      const resp = await sessionFetch('/api/chat/answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          questionnaire_id: questionnaireId,
          answers,
          session_id: sessionId.value,
        }),
      })
      if (!resp.ok) throw new Error('请检查网络或重新登录')
      const result = await resp.json()
      if (result.success !== true) throw new Error(result.message || '问卷已过期')
    } catch (e: unknown) {
      if (requestRevision !== revision || msg.questionnaire?.questionnaire_id !== questionnaireId)
        return
      const message = e instanceof Error ? e.message : '提交未完成'
      // 失败时保留问卷卡片并置错误态，供用户重试（避免后端一直等答案、SSE 挂起导致卡死）
      // 重试期间仍是用户时间，重新开窗
      clarifyWaitBeganAt = performance.now()
      if (msg) {
        msg.questionnaireError = `提交答案失败：${message}，请重试`
      }
      error.value = `提交答案失败：${message}`
      return
    }

    // 仅成功时清空卡片；keyed 查找防 Q2 到达后 Q1 迟到 clear 误删
    const fresh = messages.value.find((m) => m.questionnaire?.questionnaire_id === questionnaireId)
    if (fresh) {
      fresh.questionnaire = undefined
      fresh.questionnaireError = undefined
    }
  }

  return {
    effort,
    sessionId,
    sessionTitle,
    messages,
    isStreaming,
    loadingHistory,
    error,
    sendMessage,
    loadHistory,
    clearChat,
    submitAnswers,
  }
})
