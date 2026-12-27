<script setup lang="ts">
import { computed, ref, nextTick, watch, onMounted, onBeforeUnmount, useTemplateRef } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useChatStore } from '../stores/chat'
import ChatInput from '../components/chat/ChatInput.vue'
import ChatMessage from '../components/chat/ChatMessage.vue'
import { consumeContext } from '../utils/privateStorage'
import { shouldSuggestTriage } from '../utils/triageRouting'

const route = useRoute()
const router = useRouter()
const chatStore = useChatStore()
const messagesContainer = ref<HTMLElement | null>(null)
const composer = useTemplateRef('composer')
const triageSuggestion = ref('')
const previewUrl = ref('')
const preview = useTemplateRef('preview')
async function previewImage(url: string) {
  previewUrl.value = url
  await nextTick()
  preview.value?.showModal()
}
let viewportObserver: ResizeObserver | undefined
let atBottom = true

function trackScroll() {
  const el = messagesContainer.value
  if (el) atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 32
}

function scrollToBottom() {
  nextTick(() => {
    if (messagesContainer.value) {
      messagesContainer.value.scrollTop = messagesContainer.value.scrollHeight
    }
  })
}

const initialQuestion = computed(() => String(route.query.ask || ''))

async function handleSend(question: string, images?: string[]) {
  if (chatStore.loadingHistory || chatStore.isStreaming) return
  triageSuggestion.value = shouldSuggestTriage(question) ? question : ''
  const context = initialQuestion.value ? consumeContext() : undefined
  const response = chatStore.sendMessage(question, images, context)
  // 在请求开始时消耗已带入的问题，避免迟到的回复把用户从别的页面带回聊天。
  if (initialQuestion.value && route.name === 'Chat') await router.replace({ name: 'Chat' })
  await response
}

function openTriage(symptom = '') {
  void router.push({
    name: 'Triage',
    query: symptom ? { symptom } : {},
  })
}

watch(
  () => chatStore.messages.length,
  () => {
    atBottom = true
    scrollToBottom()
  },
)
watch(
  [
    () => chatStore.messages.at(-1)?.content,
    () => chatStore.messages.at(-1)?.thinkingSteps?.length,
  ],
  () => {
    if (atBottom) scrollToBottom()
  },
)
watch(
  () => chatStore.messages.at(-1)?.questionnaire?.questionnaire_id,
  (id) => {
    if (id && atBottom) scrollToBottom()
  },
)
// 清空和切换会话会替换消息数组，流式更新只修改当前数组。
watch(
  () => chatStore.messages,
  () => {
    preview.value?.close()
    composer.value?.reset()
    triageSuggestion.value = ''
  },
)

onMounted(() => {
  // 键盘和输入区高度变化时，只跟随原本就在末尾的对话。
  if (messagesContainer.value && typeof ResizeObserver !== 'undefined') {
    viewportObserver = new ResizeObserver(() => {
      if (atBottom && chatStore.messages.length) scrollToBottom()
    })
    viewportObserver.observe(messagesContainer.value)
  }
})

onBeforeUnmount(() => viewportObserver?.disconnect())

function retryHistory() {
  const id = route.params.sessionId
  if (typeof id === 'string' && id) void chatStore.loadHistory(id)
}

const historyFailed = computed(
  () => !!route.params.sessionId && !chatStore.sessionId && !!chatStore.error,
)
watch(
  () => route.params.sessionId,
  (id, oldId) => {
    if (typeof id === 'string' && id) {
      if (chatStore.sessionId !== id) retryHistory()
      else scrollToBottom()
    } else if (oldId || chatStore.loadingHistory || initialQuestion.value) {
      chatStore.clearChat()
    } else {
      scrollToBottom()
    }
  },
  { immediate: true },
)
</script>

<template>
  <div class="chat-pane flex flex-col h-full min-h-0 min-w-0 overflow-hidden">
    <!-- 消息列表 -->
    <div
      ref="messagesContainer"
      class="flex-1 min-h-0 overflow-y-auto overscroll-contain wrap-anywhere"
      @scroll="trackScroll"
    >
      <div
        v-if="chatStore.loadingHistory"
        class="p-8 text-center text-sm text-slate-600"
        role="status"
      >
        正在加载会话…
      </div>
      <div v-else-if="historyFailed" class="p-8 text-center text-sm text-slate-700" role="alert">
        <p>{{ chatStore.error }}</p>
        <button class="mt-3 p-3 text-blue-700" @click="retryHistory">重新加载</button>
        <router-link class="p-3 text-blue-700" to="/chat">新建会话</router-link>
      </div>
      <!-- 空状态 -->
      <div
        v-else-if="chatStore.messages.length === 0"
        class="min-h-full flex flex-col items-center justify-center text-slate-400 px-4 py-4 sm:py-6"
      >
        <div
          class="size-14 mb-3 sm:size-20 sm:mb-5 rounded-full bg-blue-50 flex items-center justify-center"
        >
          <svg
            class="size-8 sm:size-10 text-blue-400"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              stroke-linecap="round"
              stroke-linejoin="round"
              stroke-width="1.5"
              d="M9 12h.01M15 12h.01M12 3a9 9 0 100 18 9 9 0 000-18zM9 16s1.5 2 3 2 3-2 3-2"
            />
          </svg>
        </div>
        <h2 class="text-xl sm:text-2xl font-semibold text-slate-700 mb-1.5 sm:mb-2">
          健康咨询助手
        </h2>
        <p class="text-sm max-w-md text-center text-slate-500 leading-5 sm:leading-6">
          适合了解疾病知识、用药常识和日常健康管理，不替代诊断或线下就医。
        </p>
        <div class="grid grid-cols-1 sm:grid-cols-3 gap-2 sm:gap-2.5 mt-4 sm:mt-7 max-w-lg w-full">
          <button
            v-for="q in ['高血压患者饮食注意事项', '服用布洛芬有哪些注意事项', '怎样改善睡眠质量']"
            :key="q"
            @click="handleSend(q)"
            class="flex min-h-11 items-center gap-2 text-left text-sm text-slate-600 px-3 py-2 sm:py-3 bg-white border border-slate-200 rounded-xl shadow-sm hover:border-blue-300 hover:shadow-md hover:-translate-y-px hover:text-blue-600 transition-all"
          >
            <svg
              class="w-4 h-4 shrink-0 text-blue-400"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                stroke-linecap="round"
                stroke-linejoin="round"
                stroke-width="1.5"
                d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"
              />
            </svg>
            <span>{{ q }}</span>
          </button>
        </div>
        <button
          type="button"
          class="mt-3 sm:mt-4 flex w-full max-w-lg items-center justify-between gap-2 sm:gap-4 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 sm:px-4 sm:py-3 text-left transition hover:border-amber-300 hover:bg-amber-100/70"
          @click="openTriage()"
        >
          <span>
            <span class="block text-sm font-medium text-amber-950">正在经历身体不适？</span>
            <span class="mt-0.5 block text-xs text-amber-800">
              用症状分诊判断就医紧急度，通常约 2 分钟
            </span>
          </span>
          <span class="shrink-0 text-sm font-semibold text-amber-900">开始分诊 →</span>
        </button>
      </div>

      <!-- 消息列表 -->
      <div v-else>
        <ChatMessage
          v-for="(msg, index) in chatStore.messages"
          :key="msg.id"
          :message="msg"
          @preview-image="previewImage"
          :show-disclaimer="
            msg.role === 'assistant' && index === chatStore.messages.length - 1 && !msg.isStreaming
          "
        />
      </div>
      <div
        v-if="triageSuggestion && !chatStore.messages.at(-1)?.isGeneral"
        class="border-t border-amber-100 bg-amber-50/80 px-4 py-3"
        aria-live="polite"
      >
        <div class="mx-auto flex max-w-3xl items-center gap-3">
          <div class="min-w-0 flex-1">
            <p class="text-sm font-medium text-amber-950">这是你当前正在经历的不适吗？</p>
            <p class="mt-0.5 text-xs text-amber-800">
              健康咨询会继续回答；如需判断是否应该就医，建议完成症状分诊。
            </p>
          </div>
          <button
            type="button"
            class="shrink-0 rounded-lg bg-amber-900 px-3 py-2 text-xs font-semibold text-white transition hover:bg-amber-800"
            @click="openTriage(triageSuggestion)"
          >
            开始分诊
          </button>
          <button
            type="button"
            class="shrink-0 p-1 text-amber-700 transition hover:text-amber-950"
            aria-label="关闭症状分诊提示"
            @click="triageSuggestion = ''"
          >
            ×
          </button>
        </div>
      </div>
    </div>

    <!-- 输入框 -->
    <ChatInput
      ref="composer"
      v-model:effort="chatStore.effort"
      class="shrink-0"
      :disabled="chatStore.isStreaming || chatStore.loadingHistory || historyFailed"
      :initial-value="initialQuestion"
      @send="handleSend"
    />
    <dialog
      v-if="previewUrl"
      ref="preview"
      aria-label="图片预览"
      class="m-auto max-h-[90dvh] max-w-[95vw] overflow-auto rounded-xl bg-slate-950 text-white backdrop:bg-black/75"
      @click.self="preview?.close()"
      @close="previewUrl = ''"
    >
      <button type="button" class="ml-auto block min-h-11 px-4 text-sm" @click="preview?.close()">
        关闭预览
      </button>
      <img :src="previewUrl" class="max-h-[78dvh] max-w-full object-contain" alt="上传图片大图" />
    </dialog>
  </div>
</template>

<style scoped>
.chat-pane {
  container: conversation / size;
}
</style>
