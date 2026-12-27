<script setup lang="ts">
import { computed, watch, onBeforeUnmount } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import QuestionnaireCard from '../components/chat/QuestionnaireCard.vue'
import EmergencyNotice from '../components/triage/EmergencyNotice.vue'
import RiskResultCard from '../components/triage/RiskResultCard.vue'
import TriageStartCard from '../components/triage/TriageStartCard.vue'
import { stageContext } from '../utils/privateStorage'
import { useTriageStore } from '../stores/triage'
import type { QuestionnaireData } from '../types'

const store = useTriageStore()
const route = useRoute()
const router = useRouter()
const initialSymptom = computed(() => String(route.query.symptom || ''))

const questionnaire = computed<QuestionnaireData | null>(() => {
  const value = store.current?.questionnaire
  if (!value) return null
  return {
    questionnaire_id: value.questionnaire_id,
    questions: value.questions.map((question, index) => ({
      id: question.id,
      header: `第 ${index + 1} 项`,
      text: question.text,
      type: question.type,
      required: question.required,
      options: (question.options || []).map((label) => ({ label })),
    })),
  }
})

async function start(symptom: string) {
  const created = await store.start(symptom)
  if (created) await router.replace(`/triage/${created.task.task_id}`)
}

async function restart() {
  store.reset()
  await router.replace('/triage')
}

async function continueConsultation() {
  const current = store.current
  const result = current?.result
  if (!current || !result) return
  stageContext({ triage_task_id: current.task.task_id })
  await router.push({
    name: 'Chat',
    query: { ask: '请结合刚才的症状分诊结果，说明接下来需要注意的护理事项。' },
  })
}

async function cancel() {
  if (await store.cancel()) await router.replace('/triage')
}

watch(
  [() => route.params.taskId, initialSymptom],
  ([id, symptom]) => {
    const taskId = typeof id === 'string' ? id : undefined
    if (!taskId && symptom) return store.reset()
    if (taskId && taskId === store.current?.task.task_id) return
    void store.restore(taskId)
  },
  { immediate: true },
)
onBeforeUnmount(store.invalidate)
</script>

<template>
  <div class="h-full overflow-y-auto bg-slate-50">
    <TriageStartCard
      v-if="!store.current"
      :key="initialSymptom"
      :loading="store.loading"
      :initial-symptom="initialSymptom"
      @start="start"
    />
    <div
      v-if="store.error"
      role="alert"
      class="mx-auto mt-4 max-w-3xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800"
    >
      {{ store.error }}
    </div>
    <div v-if="store.current" class="mx-auto max-w-3xl px-4 py-6 sm:px-6">
      <div class="mb-4 flex flex-wrap items-center justify-between gap-3">
        <p class="text-sm text-slate-500">
          分诊记录 {{ new Date(store.current.task.created_at).toLocaleString('zh-CN') }}
        </p>
        <div class="flex items-center gap-4">
          <button
            v-if="store.current.task.status === 'collecting'"
            class="text-sm font-medium text-red-700 hover:text-red-900"
            @click="cancel"
            :disabled="store.loading"
          >
            放弃分诊
          </button>
          <button
            class="text-sm font-medium text-blue-700 hover:text-blue-900"
            @click="restart"
            :disabled="store.loading"
          >
            重新评估
          </button>
        </div>
      </div>
      <EmergencyNotice
        v-if="store.current.result?.risk_level === 'emergency'"
        :result="store.current.result"
      />
      <RiskResultCard
        v-else-if="store.current.result"
        :result="store.current.result"
        @continue-consultation="continueConsultation"
      />
      <QuestionnaireCard
        v-else-if="questionnaire"
        :key="questionnaire.questionnaire_id"
        :questionnaire="questionnaire"
        :error="store.error || undefined"
        @submit="store.submitAnswers"
      />
      <div v-else class="py-16 text-center text-sm text-slate-500">
        <p v-if="store.loading">正在评估...</p>
        <p v-else-if="store.current.task.status === 'cancelled'">本次分诊已取消，可重新评估。</p>
        <p v-else-if="store.current.task.status === 'failed'">
          本次分诊已过期或未完成，请重新评估。
        </p>
        <button v-else class="text-blue-700" @click="store.restore(store.current.task.task_id)">
          刷新分诊状态
        </button>
      </div>
    </div>
  </div>
</template>
