import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { TriageTaskResponse } from '../types'
import { answerTriage, createTriage, deleteTriage, getTriage } from '../api/triage'
import { cancelHealthTask } from '../api/tasks'
import { useLatestRequest } from '../composables/useLatestRequest'
import { localTask } from '../utils/privateStorage'

export const useTriageStore = defineStore('triage', () => {
  const current = ref<TriageTaskResponse | null>(null)
  const { loading, error, run, invalidate } = useLatestRequest('分诊操作失败，请重试')

  function show(value: TriageTaskResponse, automatic = false) {
    const ended = ['failed', 'cancelled'].includes(value.task.status)
    current.value = ended && automatic ? null : value
    if (!ended) localTask(value.task.task_id)
    else if (localTask() === value.task.task_id) localTask(null)
  }

  function start(symptom: string) {
    if (loading.value) return
    return run(() => createTriage(symptom), show)
  }

  function restore(taskId?: string) {
    const id = taskId || localTask()
    current.value = null
    if (!id) return invalidate()
    return run(
      async () => {
        try {
          return await getTriage(id)
        } catch (reason) {
          if (
            (reason as { response?: { status: number } })?.response?.status === 404 &&
            localTask() === id
          ) {
            localTask(null)
          }
          throw reason
        }
      },
      (value) => show(value, !taskId),
    )
  }

  function submitAnswers(answers: Record<string, unknown>) {
    const questionnaire = current.value?.questionnaire
    const taskId = current.value?.task.task_id
    if (!questionnaire || !taskId || loading.value) return
    return run(() => answerTriage(taskId, questionnaire.questionnaire_id, answers), show)
  }

  async function finish(action: (taskId: string) => Promise<unknown>) {
    const id = current.value?.task.task_id
    if (!id || loading.value) return false
    const done = await run(async () => {
      await action(id)
      return true
    })
    if (done) reset()
    return !!done
  }

  function reset() {
    invalidate()
    current.value = null
    localTask(null)
  }

  return {
    current,
    loading,
    error,
    start,
    restore,
    submitAnswers,
    remove: () => finish(deleteTriage),
    cancel: () => finish(cancelHealthTask),
    reset,
    invalidate,
  }
})
