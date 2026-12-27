<script setup lang="ts">
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { useChatStore } from '../../stores/chat'

defineEmits<{ openMenu: [] }>()
const route = useRoute()
const chatStore = useChatStore()

const pageTitles: Record<string, string> = {
  Chat: '健康咨询',
  OChat: '调试对话',
  Knowledge: '知识库运营',
  Dashboard: '仪表盘',
  Traces: 'Trace 追踪',
  TraceDetail: 'Trace 详情',
  Evolution: '自进化中心',
  Evaluations: '离线评测',
  QQBot: 'QQ 群机器人',
  Personal: '个人中心',
  Triage: '就医紧急度评估',
  TriageDetail: '症状分诊结果',
  KnowledgeCenter: '健康知识中心',
  Reports: '报告解读',
  ReportDetail: '报告详情',
}

const title = computed(() => {
  const name = route.name as string
  if (name === 'ChatSession') {
    return chatStore.sessionTitle || '健康咨询'
  }
  return pageTitles[name] || 'MedicalMind'
})

const portalLabel = computed(() => (route.meta.portal === 'o' ? '运营端' : '用户端'))
const isOPortal = computed(() => route.meta.portal === 'o')
</script>

<template>
  <header
    class="h-14 lg:h-16 surface-card border-b border-slate-200/80 flex items-center pl-1 pr-4 lg:px-6 shrink-0"
  >
    <button
      type="button"
      aria-label="打开导航菜单"
      aria-haspopup="dialog"
      class="mr-1 flex size-11 shrink-0 items-center justify-center rounded-lg text-slate-600 hover:bg-slate-100 lg:hidden"
      @click="$emit('openMenu')"
    >
      <svg class="size-5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
        <path stroke-linecap="round" stroke-width="2" d="M3 6h18M3 12h18M3 18h18" />
      </svg>
    </button>
    <h1 class="min-w-0 flex-1 truncate text-lg font-medium text-slate-800">{{ title }}</h1>
    <span
      class="ml-4 shrink-0 rounded-full px-2.5 py-1 text-xs font-medium"
      :class="isOPortal ? 'bg-indigo-50 text-indigo-700' : 'bg-blue-50 text-blue-700'"
    >
      {{ portalLabel }}
    </span>
  </header>
</template>
