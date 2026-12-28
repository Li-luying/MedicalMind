import { defineStore } from 'pinia'
import { computed, reactive, ref, watch } from 'vue'
import { useAuthStore } from './auth'
import { loadEffort, saveEffort, type ReasoningEffort } from '../utils/reasoningEffort'
import { loadStyle, saveStyle } from '../utils/answerStyle'
import type { ChatMessage, SessionTurn, AnswerStyle } from '../types'
import { sessionFetch } from '../api/sessionFetch'
import { useSSE } from '../composables/useSSE'
import { getSessionDetail } from '../api/session'
import { createEventAggregator } from '../utils/eventAggregator'
import { describeProgress } from '../utils/chatProgress'

let msgIdCounter = 0
function genId() {
  return `msg-${Date.now()}-${++msgIdCounter}`
}

/** 中断的轮次可能没落库。按顺序优先匹配较早的问题，避免把旧回答误当成本轮。 */
function matchesSavedTurns(messages: ChatMessage[], turns: SessionTurn[]) {
  let index = 0
  for (let i = 0; i < messages.length; i += 2) {
    const question = messages[i]
    const answer = messages[i + 1]
    const turn = turns[index]
    if (question.role !== 'user' || answer?.role !== 'assistant' || !turn) return false
    const sameQuestion =
      question.content === turn.user_message?.content &&
      JSON.stringify(question.images ?? []) === JSON.stringify(turn.user_message.images ?? [])
    if (answer.interrupted) {
      if (!sameQuestion && i + 2 < messages.length) continue
    } else if (
      !answer.assistantMessageId ||
      answer.assistantMessageId !== turn.assistant_message?.assistant_message_id
    )
      return false
    if (!sameQuestion) return false
    index++
  }
  return index === turns.length
}

export const useChatStore = defineStore('chat', () => {
  // 聊天模块仅在登录后按需加载。身份过期时立即清除当前对话和网络请求。
  const auth = useAuthStore()
  // 登录或切换账号仅恢复偏好。默认值不会覆盖用户曾经手选的档位。
  const selectedEffort = ref(loadEffort(auth.user?.user_id))
  const effort = computed({
    get: () => selectedEffort.value,
    set(value: ReasoningEffort) {
      selectedEffort.value = value
      saveEffort(auth.user?.user_id, value)
    },
  })
  const selectedStyle = ref(loadStyle(auth.user?.user_id))
  const answerStyle = computed({
    get: () => selectedStyle.value,
    set(value: AnswerStyle) {
      selectedStyle.value = value
      saveStyle(auth.user?.user_id, value)
    },
  })
  watch(
    () => auth.user?.user_id,
    (current, previous) => {
      if (previous && current !== previous) clearChat()
      selectedEffort.value = loadEffort(current)
      selectedStyle.value = loadStyle(current)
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
  let stopCurrent: (() => void) | undefined

  function stopGenerating() {
    stopCurrent?.()
  }

  const checkingRetry = ref(false)
  let retryCheck: AbortController | undefined
  // 只保留最后一次中断的上下文，不写入本地存储。
  let retryContext: { context?: Record<string, unknown> } | undefined

  async function retryLast() {
    const interrupted = messages.value.at(-1)
    const user = messages.value.at(-2)
    if (
      !interrupted?.interrupted ||
      user?.role !== 'user' ||
      !retryContext ||
      checkingRetry.value ||
      isStreaming.value ||
      loadingHistory.value
    )
      return
    const { context } = retryContext
    const sid = sessionId.value
    if (sid) {
      // 已收到会话号时，先检查服务端是否已完成本轮。不能仅凭相同问题取回旧回答。
      const current = revision
      checkingRetry.value = true
      retryCheck = new AbortController()
      try {
        const detail = await getSessionDetail(sid, { timeout: 1800, signal: retryCheck.signal })
        if (revision !== current) return
        const turns: SessionTurn[] | undefined = detail?.turns
        const last = turns?.at(-1)
        if (
          detail?.session_id === sid &&
          Array.isArray(turns) &&
          last?.assistant_message?.content?.trim() &&
          last.assistant_message.assistant_message_id &&
          matchesSavedTurns(messages.value, turns)
        ) {
          const restored = historyResponse(last, detail)
          restored.warnings = [
            ...new Set([...(interrupted.warnings ?? []), ...(restored.warnings ?? [])]),
          ]
          messages.value[messages.value.length - 1] = restored
          retryContext = undefined
          error.value = null
          return
        }
      } catch {
        // 未找到记录或查询超时，按用户这次点击重新发起请求。
      } finally {
        if (current === revision) {
          checkingRetry.value = false
          retryCheck = undefined
        }
      }
      if (current !== revision) return
    }
    return runMessage(user.content, user.images, context, interrupted)
  }

  function sendMessage(question: string, images?: string[], context?: Record<string, unknown>) {
    return runMessage(question, images, context)
  }

  async function runMessage(
    question: string,
    images: string[] | undefined,
    context: Record<string, unknown> | undefined,
    previous?: ChatMessage,
  ) {
    if (
      checkingRetry.value ||
      loadingHistory.value ||
      isStreaming.value ||
      (!question.trim() && !images?.length)
    )
      return
    const requestRevision = ++revision

    error.value = null

    retryContext = undefined
    if (!previous)
      messages.value.push({
        id: genId(),
        role: 'user',
        content: question,
        images: images || [],
        timestamp: new Date().toISOString(),
      })

    // 流只更新这一条响应式消息，避免每个分片都扫描整段历史。
    const msg = reactive<ChatMessage>({
      id: genId(),
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString(),
      isStreaming: true,
      isConnecting: true,
      agentEvents: [],
      thinkingBlocks: [],
      thinkingSteps: [],
      warnings: [...(previous?.warnings ?? [])],
      suggestions: [],
    })
    if (previous) messages.value[messages.value.length - 1] = msg
    else messages.value.push(msg)

    let isDone = false
    let pending = ''
    let frame: number | undefined

    function flushContent() {
      if (frame !== undefined) cancelAnimationFrame(frame)
      frame = undefined
      if (pending && requestRevision === revision) msg.content += pending
      pending = ''
    }

    function finish() {
      isDone = true
      stopCurrent = undefined
      msg.questionnaire = undefined
      msg.isConnecting = false
      msg.verifying = false
      msg.isStreaming = false
      isStreaming.value = false
    }

    function interrupt(reason?: string) {
      if (isDone || requestRevision !== revision) return
      flushContent()
      if (reason) error.value = reason
      retryContext = { context }
      msg.interrupted = true
      msg.interruptionReason =
        reason || (msg.content ? '已停止生成，以上回答不完整。' : '已停止生成。')
      finish()
    }

    stopCurrent = () => {
      interrupt()
      revision++
      disconnect()
    }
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
          ...(answerStyle.value !== 'auto' ? { answer_style: answerStyle.value } : {}),
          session_id: sessionId.value,
          images: images?.length ? images : undefined,
          context,
        },
        {
          onStart(data) {
            if (requestRevision !== revision) return
            msg.isConnecting = false
            sessionId.value = data.session_id
          },
          onIntentClassified(data) {
            aggregator.consume('intent_classified', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.thinkingBlocks = [...snapshot.thinkingBlocks]
          },
          onTaskDecomposed(data) {
            aggregator.consume('task_decomposed', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.agentEvents = [...snapshot.agentEvents]
            msg.delegations = [...snapshot.delegations]
          },
          onAgentStart(data) {
            aggregator.consume('agent_start', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.agentEvents = [...snapshot.agentEvents]
          },
          onAgentComplete(data) {
            aggregator.consume('agent_complete', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.agentEvents = [...snapshot.agentEvents]
          },
          onImmediateWarning(data) {
            if (isDone || requestRevision !== revision) return
            const warning = data.message.trim()
            msg.isConnecting = false
            if (!msg.warnings?.includes(warning)) msg.warnings?.push(warning)
          },
          onThinkingProgress(data) {
            if (isDone || requestRevision !== revision) return
            msg.isConnecting = false
            msg.verifying = data.stage === 'verify'
            if (data.stage === 'chat') msg.isGeneral = true
            const step = describeProgress(data)
            if (step && msg.thinkingSteps && !msg.thinkingSteps.includes(step)) {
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
            msg.thinkingBlocks = [...snapshot.thinkingBlocks]
          },
          onAgentToolStep(data) {
            aggregator.consume('agent_tool_step', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.thinkingBlocks = [...snapshot.thinkingBlocks]
          },
          onAgentThinkingDone(data) {
            aggregator.consume('agent_thinking_done', data as Record<string, unknown>)
            const snapshot = aggregator.getSnapshot()
            msg.thinkingBlocks = [...snapshot.thinkingBlocks]
          },
          onAgentContentDelta(data) {
            if (isDone || requestRevision !== revision || data.data?.is_final === false) return
            const token = data.data?.token
            if (typeof token !== 'string' || !token) return
            msg.verifying = false
            pending += token
            // 首个可见分片立即展示。后续分片每帧只触发一次 Markdown 渲染和滚动。
            if (firstTokenAt === null) {
              if (!token.trim()) return
              firstTokenAt = performance.now()
              msg.isConnecting = false
              if (data.data?.is_final && synthesizeStartedAt !== null) {
                aggregator.markSynthesizeFirstToken((firstTokenAt - synthesizeStartedAt) / 1000)
                msg.thinkingBlocks = [...aggregator.getSnapshot().thinkingBlocks]
                synthesizeStartedAt = null
              }
              flushContent()
            } else if (frame === undefined) {
              frame = requestAnimationFrame(() => {
                frame = undefined
                flushContent()
              })
            }
          },
          onAgentQuestionnaire(data) {
            if (isDone || requestRevision !== revision) return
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
          },
          onAgentQuestionnaireCancelled(data) {
            const d = (data.data || data) as Record<string, unknown>
            if (isDone || requestRevision !== revision || !msg.questionnaire) return
            if (msg.questionnaire.questionnaire_id !== d.questionnaire_id) return
            settleClarifyWait()
            msg.questionnaire = undefined
          },
          onSuggestions(data) {
            msg.suggestions = data.suggestions
          },
          onDone(data) {
            if (isDone || requestRevision !== revision) return
            // 终态不依赖下一帧，后台标签页也能即时校正或保留缓冲正文。
            if (data.answer) pending = ''
            flushContent()
            // Some responses only provide the complete answer in `done`.
            // Use its arrival as a conservative TTFT fallback in that case.
            if (firstTokenAt === null && data.answer?.trim()) {
              firstTokenAt = performance.now()
            }
            const clientTtft =
              firstTokenAt === null
                ? undefined
                : Math.max(0, firstTokenAt - requestStartedAt - clarifyWaitMs) / 1000
            // 优先使用后端权威的首 token 用时（秒），客户端测量仅作兜底
            const timeToFirstToken =
              data.time_to_first_token != null ? data.time_to_first_token : clientTtft
            if (!data.answer?.trim() && !msg.content.trim()) {
              interrupt('未收到完整回答，请重试。')
              return
            }
            if (Array.isArray(data.suggestions)) msg.suggestions = data.suggestions
            msg.citations = data.citations ?? []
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
            finish()
          },
          onError(data) {
            interrupt(data.error || '问诊服务暂不可用，请稍后重试。')
          },
          onStreamEnd() {
            interrupt('回答中断，未收到完整内容，请重试。')
          },
        },
      )
    } catch (e: unknown) {
      if (isDone || requestRevision !== revision) return
      interrupt(
        e instanceof Error && !(e instanceof TypeError) && e.name !== 'AbortError'
          ? e.message
          : '网络连接中断，请重试。',
      )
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
    const warnings = new Set<string>()
    let isGeneral = false

    for (const item of rawEvents) {
      const eventType = item.event || ''
      if (SKIP_EVENT_TYPES.has(eventType)) continue
      if (eventType === 'immediate_warning') {
        const warning = item.data?.message
        if (typeof warning === 'string' && warning.trim()) warnings.add(warning.trim())
      } else if (eventType === 'thinking_progress') {
        if (item.data?.stage === 'chat') isGeneral = true
        const step = describeProgress(item.data)
        if (step) thinkingSteps.add(step)
      } else {
        aggregator.consume(eventType, item.data || {})
      }
    }

    aggregator.finalize()
    return {
      ...aggregator.getSnapshot(),
      thinkingSteps: [...thinkingSteps],
      warnings: [...warnings],
      isGeneral,
    }
  }

  function historyResponse(turn: SessionTurn, detail: Record<string, unknown>): ChatMessage {
    const rawEvents = (turn.assistant_message.agent_events || []) as Array<{
      event: string
      data: Record<string, unknown>
    }>
    const { agentEvents, thinkingBlocks, thinkingSteps, warnings, isGeneral, delegations } =
      reconstructFromEvents(rawEvents)
    const am = turn.assistant_message as Record<string, unknown>
    return {
      fromHistory: true,
      warnings,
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
    }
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
            messages.value.push(historyResponse(turn, detail))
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
          const { agentEvents, thinkingBlocks, thinkingSteps, warnings, isGeneral } =
            reconstructFromEvents(rawEvents)

          messages.value.push({
            id: genId(),
            role: 'assistant',
            content: detail.answer as string,
            fromHistory: true,
            warnings,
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
    stopGenerating()
    retryContext = undefined
    retryCheck?.abort()
    retryCheck = undefined
    checkingRetry.value = false
    revision++
    loadingHistory.value = false
    clarifyWaitBeganAt = null
    clarifyWaitMs = 0
    messages.value = []
    sessionId.value = null
    sessionTitle.value = null
    error.value = null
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

    if (requestRevision !== revision) return
    // 仅成功时清空卡片；keyed 查找防 Q2 到达后 Q1 迟到 clear 误删
    const fresh = messages.value.find((m) => m.questionnaire?.questionnaire_id === questionnaireId)
    if (fresh) {
      fresh.questionnaire = undefined
      fresh.questionnaireError = undefined
    }
  }

  return {
    effort,
    answerStyle,
    checkingRetry,
    retryLast,
    sessionId,
    sessionTitle,
    messages,
    isStreaming,
    loadingHistory,
    error,
    sendMessage,
    stopGenerating,
    loadHistory,
    clearChat,
    submitAnswers,
  }
})
