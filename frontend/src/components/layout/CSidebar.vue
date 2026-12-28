<script setup lang="ts">
import { computed, ref, onBeforeUnmount, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { useChatStore } from '../../stores/chat'
import { useAuthStore } from '../../stores/auth'
import { getSessions, deleteSession } from '../../api/session'
import { getPersonalInfo } from '../../api/personal'
import type { SessionItem } from '../../types'

const router = useRouter()
const route = useRoute()
const chatStore = useChatStore()
const auth = useAuthStore()

const navItems = [
  {
    path: '/chat',
    label: '健康咨询',
    icon: 'M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z',
  },
  {
    path: '/triage',
    label: '症状分诊',
    icon: 'M12 8v4l3 2m6-2a9 9 0 11-18 0 9 9 0 0118 0z',
  },
  {
    path: '/knowledge',
    label: '知识中心',
    icon: 'M12 6.25a6.75 6.75 0 00-8-1.5v13a6.75 6.75 0 018 1.5m0-13a6.75 6.75 0 018-1.5v13a6.75 6.75 0 00-8 1.5m0-13v13',
  },
  {
    path: '/reports',
    label: '报告解读',
    icon: 'M9 12h6m-6 4h6M9 8h2m-5-5h8l4 4v14H6V3z',
  },
]

const PAGE_SIZE = 20
type RecentSession = Pick<SessionItem, 'session_id' | 'first_question' | 'created_at'>
const sessions = ref<RecentSession[]>([])
const loading = ref(false)
const hasMore = ref(true)
const listError = ref('')
const deleting = ref(false)
const deleteError = ref('')
const pendingCount = ref(0)
let sessionRequest = 0
let pendingRequest = 0
let deleteRequest = 0

function invalidateRequests() {
  sessionRequest++
  pendingRequest++
  deleteRequest++
  loading.value = false
  listError.value = ''
  deleting.value = false
  deleteError.value = ''
}
onBeforeUnmount(invalidateRequests)

function currentSession(id: string): RecentSession {
  const first = chatStore.messages[0]
  return {
    session_id: id,
    first_question: chatStore.sessionTitle || first?.content || '新会话',
    created_at: first?.timestamp || new Date().toISOString(),
  }
}

// 未保存的占位条目不计入分页偏移。中断后自动移除，重试时仍显示同一会话。
const visibleSessions = computed(() => {
  const id = chatStore.sessionId
  if (!id || !chatStore.isStreaming || sessions.value.some((item) => item.session_id === id)) {
    return sessions.value
  }
  return [currentSession(id), ...sessions.value]
})

async function loadPendingCount() {
  const request = ++pendingRequest
  if (!auth.isAuthenticated) {
    pendingCount.value = 0
    return
  }
  try {
    const data = await getPersonalInfo()
    if (request === pendingRequest) pendingCount.value = (data.pending_items || []).length
  } catch {
    if (request === pendingRequest) pendingCount.value = 0
  }
}

async function loadSessions() {
  if (!auth.isAuthenticated || loading.value || !hasMore.value) return
  const request = ++sessionRequest
  loading.value = true
  listError.value = ''
  try {
    // 只有已保存的会话占用服务端 offset，新增和删除会同步改变列表长度。
    const items = await getSessions(PAGE_SIZE, sessions.value.length)
    if (request !== sessionRequest) return
    const known = new Set(sessions.value.map((item) => item.session_id))
    for (const item of items) {
      if (known.has(item.session_id)) continue
      sessions.value.push(item)
      known.add(item.session_id)
    }
    hasMore.value = items.length === PAGE_SIZE
  } catch {
    if (request === sessionRequest) listError.value = '会话列表加载失败，点击重试'
  } finally {
    if (request === sessionRequest) loading.value = false
  }
}

function openSession(session: RecentSession) {
  if (chatStore.sessionId === session.session_id && route.path.startsWith('/chat')) return
  void router.push({ name: 'ChatSession', params: { sessionId: session.session_id } })
}

async function handleDelete(sessionId: string, e: Event) {
  e.stopPropagation()
  if (deleting.value || !window.confirm('确定删除这条会话吗？')) return
  const request = ++deleteRequest
  deleting.value = true
  deleteError.value = ''
  try {
    await deleteSession(sessionId)
    if (request !== deleteRequest) return
    // 正在请求的分页结果可能仍包含被删项，不允许其复活。
    sessionRequest++
    loading.value = false
    sessions.value = sessions.value.filter((s) => s.session_id !== sessionId)
    if (chatStore.sessionId === sessionId || route.params.sessionId === sessionId) {
      chatStore.clearChat()
      if (route.params.sessionId === sessionId) void router.replace('/chat')
    }
  } catch {
    if (request === deleteRequest) deleteError.value = '删除未完成，请稍后重试'
  } finally {
    if (request === deleteRequest) deleting.value = false
  }
}

function newChat() {
  chatStore.clearChat()
  router.push('/chat')
}

function formatTime(dateStr: string): string {
  if (!dateStr) return ''
  try {
    const d = new Date(dateStr)
    const now = new Date()
    const today = new Date(now.getFullYear(), now.getMonth(), now.getDate())
    const yesterday = new Date(today.getTime() - 86400000)
    const dateOnly = new Date(d.getFullYear(), d.getMonth(), d.getDate())

    const hh = String(d.getHours()).padStart(2, '0')
    const mm = String(d.getMinutes()).padStart(2, '0')

    if (dateOnly.getTime() === today.getTime()) return `${hh}:${mm}`
    if (dateOnly.getTime() === yesterday.getTime()) return `昨天 ${hh}:${mm}`
    return `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
  } catch {
    return dateStr
  }
}

function truncate(str: string, len: number): string {
  if (!str) return '未命名会话'
  return str.length > len ? str.slice(0, len) + '…' : str
}

watch(
  () => auth.user?.user_id,
  (userId) => {
    invalidateRequests()
    sessions.value = []
    hasMore.value = true
    pendingCount.value = 0
    if (userId) {
      void loadSessions()
      void loadPendingCount()
    }
  },
  { immediate: true, flush: 'sync' },
)

watch(
  () => chatStore.sessionId,
  (id) => {
    if (id && chatStore.isStreaming && !chatStore.sessionTitle) {
      chatStore.sessionTitle = currentSession(id).first_question
    }
  },
  { flush: 'sync' },
)

// done 在持久化之后才有消息 ID。重试恢复已保存的回答也可走这里，浏览旧记录则跳过。
watch(
  () => chatStore.messages.at(-1)?.assistantMessageId,
  (messageId) => {
    const id = chatStore.sessionId
    if (!messageId || !id || !auth.isAuthenticated || chatStore.loadingHistory) return
    const index = sessions.value.findIndex((item) => item.session_id === id)
    if (index === 0) return
    const item = index < 0 ? currentSession(id) : sessions.value.splice(index, 1)[0]
    sessions.value.unshift(item)
  },
  { flush: 'sync' },
)

watch(
  () => route.path,
  (path, previous) => {
    if (previous === '/personal' && path !== previous) void loadPendingCount()
  },
)
</script>

<template>
  <aside
    class="w-60 h-full min-h-[36rem] lg:min-h-0 flex flex-col shrink-0 overflow-hidden text-slate-200 bg-gradient-to-b from-slate-900 to-slate-800 border-r border-white/5"
  >
    <!-- Logo -->
    <div class="px-4 py-4 border-b border-white/5">
      <div class="flex items-center gap-2.5">
        <div
          class="w-9 h-9 bg-gradient-to-br from-blue-500 to-blue-600 rounded-xl flex items-center justify-center text-white font-bold shadow-sm"
        >
          M
        </div>
        <div class="min-w-0">
          <div class="text-sm font-semibold text-white leading-tight">MedicalMind</div>
          <div class="text-[11px] text-slate-400 mt-0.5">健康咨询助手</div>
        </div>
      </div>
    </div>

    <!-- 新建会话 -->
    <div class="p-3">
      <button
        @click="newChat"
        class="w-full py-2.5 px-3 bg-gradient-to-r from-blue-600 to-blue-500 hover:from-blue-500 hover:to-blue-400 text-white text-sm font-medium rounded-xl shadow-sm hover:shadow-md hover:-translate-y-px transition-all flex items-center justify-center gap-2"
      >
        <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="2"
            d="M12 4v16m8-8H4"
          />
        </svg>
        新建会话
      </button>
    </div>

    <!-- 导航 -->
    <nav class="px-3 space-y-1">
      <router-link
        v-for="item in navItems"
        :key="item.path"
        :to="item.path"
        class="relative flex items-center gap-3 px-3 py-2.5 text-sm rounded-xl transition"
        :class="
          route.path.startsWith(item.path)
            ? 'bg-white/10 text-white font-medium'
            : 'text-slate-300 hover:bg-white/5 hover:text-white'
        "
      >
        <span
          v-if="route.path.startsWith(item.path)"
          class="absolute left-0 top-1/2 -translate-y-1/2 h-5 w-0.5 rounded-full bg-blue-400"
        />
        <svg class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" :d="item.icon" />
        </svg>
        {{ item.label }}
      </router-link>
    </nav>

    <!-- 最近会话列表 -->
    <div class="group/sessions flex-1 flex flex-col min-h-24 lg:min-h-0 mt-2 px-3 overflow-hidden">
      <div
        class="shrink-0 px-3 pt-1.5 pb-3 text-xs text-slate-500 font-medium uppercase tracking-wide"
      >
        最近会话
      </div>
      <div class="flex-1 min-h-0 overflow-y-auto pb-2 scrollbar-thin relative space-y-0.5">
        <p v-if="deleteError" role="alert" class="py-2 text-xs text-amber-200">{{ deleteError }}</p>
        <div
          v-for="s in visibleSessions"
          :key="s.session_id"
          @click="openSession(s)"
          class="group flex items-center justify-between px-3 py-2 text-sm rounded-lg cursor-pointer transition"
          :class="
            (chatStore.sessionId || route.params.sessionId) === s.session_id
              ? 'bg-white/10 text-white'
              : 'text-slate-300 hover:bg-white/5 hover:text-white'
          "
        >
          <div class="flex-1 min-w-0">
            <div class="truncate">{{ truncate(s.first_question, 18) }}</div>
          </div>
          <div class="flex items-center gap-1 shrink-0 ml-1">
            <span class="text-xs text-slate-500">{{ formatTime(s.created_at) }}</span>
            <button
              @click="handleDelete(s.session_id, $event)"
              aria-label="删除会话"
              :disabled="
                deleting || (chatStore.isStreaming && chatStore.sessionId === s.session_id)
              "
              class="flex size-8 items-center justify-center text-slate-400 hover:text-red-400 lg:opacity-0 group-hover:opacity-100 focus:opacity-100 transition disabled:invisible"
            >
              <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path
                  stroke-linecap="round"
                  stroke-linejoin="round"
                  stroke-width="2"
                  d="M6 18L18 6M6 6l12 12"
                />
              </svg>
            </button>
          </div>
        </div>
        <button
          v-if="!loading && hasMore && auth.isAuthenticated"
          class="w-full py-2 text-xs hover:bg-white/5 rounded-lg"
          :class="listError ? 'text-amber-200' : 'text-slate-300'"
          @click="loadSessions"
        >
          {{ listError || '加载更多会话' }}
        </button>
        <div
          v-if="loading"
          role="status"
          class="sticky bottom-0 text-center py-1.5 text-xs text-slate-500 bg-slate-900/90 backdrop-blur-sm"
        >
          加载中...
        </div>
      </div>
    </div>

    <!-- 底部：个人中心与管理入口 -->
    <div class="p-3 border-t border-white/5 space-y-1.5">
      <router-link
        to="/personal"
        class="flex items-center gap-3 px-3 py-2 text-sm rounded-xl transition relative"
        :class="
          route.path === '/personal'
            ? 'bg-white/10 text-white'
            : 'bg-white/[0.03] text-slate-300 hover:bg-white/10 hover:text-white'
        "
      >
        <svg class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="1.5"
            d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"
          />
        </svg>
        <span class="truncate">{{ auth.user?.username || '登录' }}</span>
        <span
          v-if="auth.isAdmin"
          class="text-[10px] font-medium text-blue-200 bg-blue-500/20 rounded-full px-1.5 py-0.5"
        >
          管理员
        </span>
        <span
          v-if="pendingCount > 0"
          class="absolute right-3 top-1/2 -translate-y-1/2 min-w-[18px] h-[18px] px-1 flex items-center justify-center text-[10px] font-medium bg-orange-500 text-white rounded-full"
        >
          {{ pendingCount }}
        </span>
      </router-link>
      <router-link
        v-if="auth.canAccessOPortal"
        to="/o/dashboard"
        class="flex items-center gap-3 px-3 py-2 text-sm rounded-xl transition text-slate-400 hover:bg-white/5 hover:text-white"
      >
        <svg class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="1.5"
            d="M10 6H5a2 2 0 00-2 2v10a2 2 0 002 2h14a2 2 0 002-2V8a2 2 0 00-2-2h-5M12 3v8m0 0l3-3m-3 3L9 8"
          />
        </svg>
        <span class="truncate">管理后台</span>
      </router-link>
    </div>

    <!-- 版本信息 -->
    <div class="px-3 pb-3 text-xs text-slate-600">MedicalMind v0.1.0</div>
  </aside>
</template>
