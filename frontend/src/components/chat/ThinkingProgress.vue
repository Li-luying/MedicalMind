<script setup lang="ts">
import { computed, nextTick, onUnmounted, ref, useId, watch } from 'vue'
import type { ChatMessage } from '../../types'

const props = defineProps<{ message: ChatMessage }>()
const panelId = useId()
const panel = ref<HTMLElement>()
const manual = ref<boolean>()
const waiting = computed(() => !!props.message.questionnaire)
const active = computed(
  () => !!props.message.isStreaming && !props.message.content && !waiting.value,
)
const expanded = computed(() => manual.value ?? active.value)
const steps = computed(() => props.message.thinkingSteps ?? [])
const visible = computed(() => active.value || steps.value.length > 0)
const title = computed(() => {
  if (waiting.value) return '等待补充信息'
  if (props.message.interrupted) return '回答已中断'
  return active.value ? '思考中' : '思考过程'
})

// 只计入实际处理时间。问卷挂起时暂停，完成和回放使用服务端的净首字时间。
let startedAt = 0
let accumulated = 0
let timer: ReturnType<typeof setInterval> | undefined
const elapsed = ref(0)
const seconds = computed(() => props.message.metadata?.timeToFirstToken ?? elapsed.value)
watch(
  active,
  (running) => {
    if (running) {
      startedAt = window.performance.now()
      timer = setInterval(() => {
        elapsed.value = (accumulated + window.performance.now() - startedAt) / 1000
      }, 200)
    } else if (timer !== undefined) {
      clearInterval(timer)
      timer = undefined
      accumulated += window.performance.now() - startedAt
      elapsed.value = accumulated / 1000
    }
  },
  { immediate: true },
)
onUnmounted(() => clearInterval(timer))

watch([expanded, () => steps.value.length], async () => {
  if (!expanded.value || !active.value) return
  await nextTick()
  if (panel.value) panel.value.scrollTop = panel.value.scrollHeight
})
</script>

<template>
  <div
    v-if="active && message.isConnecting"
    role="status"
    class="flex min-h-9 items-center gap-2 text-sm font-medium text-blue-700"
  >
    <span class="size-2 rounded-full bg-current motion-safe:animate-pulse" />
    {{ seconds >= 8 ? '连接较慢，正在等待服务器响应…' : '正在发送…' }}
  </div>
  <p
    v-else-if="message.verifying && message.content"
    role="status"
    class="py-2 text-sm font-medium text-blue-700"
  >
    正在核对医疗建议
  </p>
  <div v-else-if="visible" class="thinking-progress">
    <button
      type="button"
      class="flex w-full items-center gap-2 rounded-md text-left text-sm font-medium text-blue-700 min-h-9 focus-visible:outline-2 focus-visible:outline-blue-500"
      :aria-controls="panelId"
      :aria-expanded="expanded"
      @click="manual = !expanded"
    >
      <svg
        aria-hidden="true"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        stroke-width="1.6"
        class="size-4 shrink-0"
        :class="{ 'motion-safe:animate-spin': active }"
      >
        <circle cx="10" cy="10" r="8" opacity=".2" />
        <path v-if="active" stroke-linecap="round" d="M10 2a8 8 0 0 1 8 8" />
        <path v-else-if="waiting || message.interrupted" d="M8 6v8m4-8v8" />
        <path v-else stroke-linecap="round" stroke-linejoin="round" d="m6 10 3 3 5-6" />
      </svg>
      <span>{{ title }}</span>
      <span
        v-if="seconds > 0"
        aria-hidden="true"
        class="text-xs font-normal tabular-nums text-slate-500"
        >{{ seconds.toFixed(1) }} 秒</span
      >
      <svg
        class="ml-auto size-4 shrink-0 text-slate-500"
        :class="{ 'rotate-180': expanded }"
        aria-hidden="true"
        fill="none"
        viewBox="0 0 20 20"
        stroke="currentColor"
        stroke-width="1.6"
      >
        <path stroke-linecap="round" stroke-linejoin="round" d="m5 8 5 5 5-5" />
      </svg>
    </button>
    <ol
      :id="panelId"
      ref="panel"
      v-show="expanded"
      class="steps text-[13px] leading-5 text-slate-600"
      aria-live="polite"
      aria-relevant="additions text"
    >
      <li v-if="!steps.length" class="current">正在理解你的问题</li>
      <li
        v-for="(step, index) in steps"
        :key="step"
        :class="{ current: active && index === steps.length - 1 }"
      >
        {{ step }}
      </li>
    </ol>
    <p
      v-if="active && (message.verifying || seconds >= 8)"
      role="status"
      class="mt-1 text-xs leading-5 text-slate-600"
    >
      {{ message.verifying ? '核对完成后将一次显示回答。' : '仍在生成，可以先写下追问。' }}
    </p>
  </div>
</template>

<style scoped>
.steps {
  max-height: min(12rem, 26vh);
  max-height: min(12rem, 26dvh);
  overflow-y: auto;
  padding-block: 2px;
}

.steps li {
  position: relative;
  padding: 4px 4px 4px 24px;
}

.steps li:not(:last-child)::after {
  content: '';
  position: absolute;
  left: 7px;
  top: 18px;
  bottom: -10px;
  border-left: 1px solid #dbe5f5;
}

.steps li::before {
  content: '';
  position: absolute;
  top: 11px;
  left: 4.5px;
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #94a3b8;
}

.steps .current {
  color: #1d4ed8;
}

.steps .current::before {
  background: currentColor;
  box-shadow: 0 0 0 3px #dbeafe;
}
</style>
