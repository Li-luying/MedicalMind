<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { getRagStrategy, setRagStrategy, type RagStrategy } from '../../api/ragStrategy'

const options = [
  {
    value: 'classic',
    label: '经典混合检索',
    description: '用 RRF 融合 BM25 和向量检索结果，并为医疗实体加权。',
  },
  {
    value: 'adaptive',
    label: '自适应检索',
    description: '在双路检索后筛选原文。依据不足或有冲突时最多补检一次，复杂问题可能更慢。',
  },
] as const

const current = ref<RagStrategy>()
const busy = ref(false)
const error = ref('')

async function load() {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    current.value = await getRagStrategy()
  } catch {
    error.value = '读取策略失败，请重试。'
  } finally {
    busy.value = false
  }
}

async function select(strategy: RagStrategy) {
  if (busy.value || !current.value || current.value === strategy) return
  busy.value = true
  try {
    await setRagStrategy(strategy)
    current.value = strategy
  } catch {
    // 请求超时可能发生在服务端已保存之后，重新读取才能确认实际策略。
    current.value = undefined
    error.value = '未能确认切换结果，请重新读取当前策略。'
  } finally {
    busy.value = false
  }
}

onMounted(load)
</script>

<template>
  <section
    aria-label="问答检索策略"
    class="surface-card shadow-design-sm mb-4 rounded-2xl border p-3 sm:p-4"
  >
    <div class="flex flex-wrap items-center justify-between gap-2">
      <h2 class="text-sm font-semibold text-slate-900">问答检索策略</h2>
      <span role="status" class="text-xs font-medium text-blue-700">
        <template v-if="busy">{{ current ? '正在切换…' : '正在读取…' }}</template>
        <template v-else-if="current"
          >已启用{{ options.find((item) => item.value === current)?.label }}</template
        >
      </span>
    </div>
    <p class="mt-1 text-xs leading-5 text-slate-600">
      点选即保存，随时可切回。仅影响所有用户新发起的网页问答，进行中的回复不变。
    </p>
    <div
      v-if="error"
      role="alert"
      class="mt-2 flex flex-wrap items-center gap-x-3 text-sm text-red-700"
    >
      {{ error }}
      <button type="button" class="focus-ring min-h-10 font-medium text-blue-700" @click="load">
        重新读取
      </button>
    </div>
    <div class="mt-3 grid gap-2 sm:grid-cols-2" :aria-busy="busy">
      <button
        v-for="item in options"
        :key="item.value"
        type="button"
        :aria-pressed="current === item.value"
        :aria-label="item.label"
        :disabled="busy || !current"
        class="focus-ring flex min-w-0 flex-col rounded-xl border px-3 py-2.5 text-left transition-colors disabled:cursor-not-allowed"
        :class="
          current === item.value
            ? 'border-blue-500 bg-blue-50 text-blue-800'
            : 'border-slate-200 bg-white text-slate-800 enabled:hover:border-blue-400'
        "
        @click="select(item.value)"
      >
        <span class="flex w-full items-center gap-2 text-sm font-medium">
          <span
            aria-hidden="true"
            class="size-3.5 shrink-0 rounded-full bg-white"
            :class="current === item.value ? 'border-4 border-blue-600' : 'border border-slate-400'"
          />
          {{ item.label }}
          <span v-if="item.value === 'classic'" class="text-xs text-slate-500">默认</span>
        </span>
        <span class="mt-1 text-xs leading-5 text-slate-600">{{ item.description }}</span>
      </button>
    </div>
  </section>
</template>
