/**
 * 流式响应 composable（fetch + ReadableStream，换行分隔 JSON）
 */
import { sessionFetch } from '../api/sessionFetch'
import type {
  StartData,
  TaskDecomposedData,
  AgentStartData,
  AgentCompleteData,
  AgentThinkingData,
  AgentToolStepData,
  AgentThinkingDoneData,
  AgentContentDeltaData,
  AgentQuestionnaireData,
  IntentClassifiedData,
  DoneData,
  ErrorData,
  HealthTaskEventData,
} from '../types'

export interface StreamCallbacks {
  onStart?: (data: StartData) => void
  onTaskDecomposed?: (data: TaskDecomposedData) => void
  onAgentStart?: (data: AgentStartData) => void
  onAgentToolCall?: (data: Record<string, unknown>) => void
  onAgentToolResult?: (data: Record<string, unknown>) => void
  onAgentComplete?: (data: AgentCompleteData) => void
  onThinkingProgress?: (data: Record<string, unknown>) => void
  onImmediateWarning?: (data: { message: string }) => void
  onAgentThinking?: (data: AgentThinkingData) => void
  onAgentToolStep?: (data: AgentToolStepData) => void
  onAgentThinkingDone?: (data: AgentThinkingDoneData) => void
  onAgentContentDelta?: (data: AgentContentDeltaData) => void
  onAgentQuestionnaire?: (data: AgentQuestionnaireData) => void
  onAgentQuestionnaireCancelled?: (data: Record<string, unknown>) => void
  onIntentClassified?: (data: IntentClassifiedData) => void
  onTraceSpan?: (data: Record<string, unknown>) => void
  onTaskStarted?: (data: HealthTaskEventData) => void
  onRiskUpdate?: (data: HealthTaskEventData) => void
  onSafetyWarning?: (data: HealthTaskEventData) => void
  onWaitingConfirmation?: (data: HealthTaskEventData) => void
  onTaskCompleted?: (data: HealthTaskEventData) => void
  onSuggestions?: (data: { suggestions: string[] }) => void
  onDone?: (data: DoneData) => void
  onError?: (data: ErrorData) => void
  onStreamEnd?: () => void
}

// 服务端在没有可公开内容时每 15 秒发送一个空行。四次未收到数据才判定断流。
const IDLE_MS = 60_000

export function useSSE() {
  let controller: AbortController | null = null

  async function connect(url: string, body: object, callbacks: StreamCallbacks) {
    disconnect()
    const active = new AbortController()
    controller = active
    const { signal } = active
    let terminal = false
    let timer: ReturnType<typeof setTimeout> | undefined

    function clearTimer() {
      clearTimeout(timer)
    }

    function expectData() {
      clearTimer()
      timer = setTimeout(() => {
        if (terminal || signal.aborted || controller !== active) return
        terminal = true
        active.abort()
        callbacks.onError?.({ error: '长时间未收到服务器响应，请检查网络后重试。' })
      }, IDLE_MS)
    }

    function dispatch(line: string) {
      if (!line.trim() || terminal || signal.aborted || controller !== active) return
      let message
      try {
        message = JSON.parse(line)
      } catch {
        return
      }
      if (!message || typeof message.event !== 'string' || message.data == null) return
      const { event, data } = message
      switch (event) {
        case 'start':
          callbacks.onStart?.(data)
          break
        case 'task_decomposed':
          callbacks.onTaskDecomposed?.(data)
          break
        case 'agent_start':
          callbacks.onAgentStart?.(data)
          break
        case 'agent_tool_call':
          callbacks.onAgentToolCall?.(data)
          break
        case 'agent_tool_result':
          callbacks.onAgentToolResult?.(data)
          break
        case 'agent_complete':
          callbacks.onAgentComplete?.(data)
          break
        case 'thinking_progress':
          callbacks.onThinkingProgress?.(data)
          break
        case 'immediate_warning':
          if (typeof data.message === 'string' && data.message.trim())
            callbacks.onImmediateWarning?.(data)
          break
        case 'agent_thinking':
          callbacks.onAgentThinking?.(data)
          break
        case 'agent_tool_step':
          callbacks.onAgentToolStep?.(data)
          break
        case 'agent_thinking_done':
          callbacks.onAgentThinkingDone?.(data)
          break
        case 'agent_content_delta':
          callbacks.onAgentContentDelta?.(data)
          break
        case 'agent_questionnaire':
          callbacks.onAgentQuestionnaire?.(data)
          break
        case 'agent_questionnaire_cancelled':
          callbacks.onAgentQuestionnaireCancelled?.(data)
          break
        case 'intent_classified':
          callbacks.onIntentClassified?.(data)
          break
        case 'trace_span':
          callbacks.onTraceSpan?.(data)
          break
        case 'task_started':
          callbacks.onTaskStarted?.(data)
          break
        case 'risk_update':
          callbacks.onRiskUpdate?.(data)
          break
        case 'safety_warning':
          callbacks.onSafetyWarning?.(data)
          break
        case 'waiting_confirmation':
          callbacks.onWaitingConfirmation?.(data)
          break
        case 'task_completed':
          callbacks.onTaskCompleted?.(data)
          break
        case 'suggestions':
          callbacks.onSuggestions?.(data)
          break
        case 'done':
          terminal = true
          callbacks.onDone?.(data)
          break
        case 'error':
          terminal = true
          callbacks.onError?.(data)
          break
      }
    }

    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined
    // 结束事件即协议终点，不让代理延迟关闭的连接或暂停中的 read() 占用下一轮。
    function cancelReader() {
      void reader?.cancel().catch(() => {})
    }
    signal.addEventListener('abort', clearTimer, { once: true })
    try {
      expectData()
      const response = await sessionFetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
        signal,
      })
      if (signal.aborted || controller !== active) return
      if (!response.ok) {
        if (response.status === 429) throw new Error('请求过于频繁，请稍后再试')
        if (response.status === 404) throw new Error('会话或图片已失效，请重新选择')
        throw new Error('暂时无法连接问诊服务，请重试')
      }
      if (!response.body) throw new Error('未收到回答，请重试')
      reader = response.body.getReader()
      expectData()
      signal.addEventListener('abort', cancelReader, { once: true })
      const decoder = new TextDecoder()
      let buffer = ''
      while (!terminal && !signal.aborted && controller === active) {
        const { done, value } = await reader.read()
        if (done || signal.aborted || controller !== active) break
        if (value.byteLength) expectData()
        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop() || ''
        for (const line of lines) {
          dispatch(line)
          if (terminal || signal.aborted) break
        }
      }
      dispatch(buffer + decoder.decode())
      if (!terminal && !signal.aborted && controller === active) callbacks.onStreamEnd?.()
    } catch (error) {
      // 已完整收到结束事件时，底层连接随后断开不应覆盖最终答案。
      if (!terminal && !signal.aborted && controller === active) throw error
    } finally {
      clearTimer()
      signal.removeEventListener('abort', clearTimer)
      signal.removeEventListener('abort', cancelReader)
      if (terminal && !signal.aborted) cancelReader()
      reader?.releaseLock()
      if (controller === active) controller = null
    }
  }

  function disconnect() {
    controller?.abort()
    controller = null
  }

  return { connect, disconnect }
}
