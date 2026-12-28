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
const examples = [
  { topic: '睡眠', question: '怎样改善睡眠质量？' },
  { topic: '用药', question: '服用布洛芬有哪些注意事项？' },
  { topic: '饮食', question: '高血压患者饮食要注意什么？' },
]

function retryAnswer() {
  followLatest()
  void chatStore.retryLast()
}
const previewUrl = ref('')
const preview = useTemplateRef('preview')
async function previewImage(url: string) {
  previewUrl.value = url
  await nextTick()
  preview.value?.showModal()
}
let viewportObserver: ResizeObserver | undefined
const atBottom = ref(true)
const hasNewContent = ref(false)

function trackScroll() {
  const el = messagesContainer.value
  if (!el) return
  atBottom.value = el.scrollHeight - el.scrollTop - el.clientHeight < 32
  if (atBottom.value) hasNewContent.value = false
}

function followLatest() {
  atBottom.value = true
  hasNewContent.value = false
  scrollToBottom()
}

function jumpToLatest() {
  followLatest()
  messagesContainer.value?.focus({ preventScroll: true })
}

function scrollToBottom(startOfReply = false) {
  nextTick(() => {
    const el = messagesContainer.value
    if (!el || !atBottom.value) return
    if (!chatStore.messages.length) {
      el.scrollTop = 0
      return
    }
    // 复核后的整段回答或长问卷可能一次超过一屏，保留开头和风险提示。
    const reply = startOfReply && el.querySelector<HTMLElement>('[data-latest-reply]')
    if (reply && el.clientHeight && reply.offsetHeight > el.clientHeight + 32) {
      el.scrollTop += reply.getBoundingClientRect().top - el.getBoundingClientRect().top
      trackScroll()
      return
    }
    el.scrollTop = el.scrollHeight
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

watch(() => chatStore.messages.length, followLatest)
watch(
  [
    () => chatStore.messages.at(-1)?.content,
    () => chatStore.messages.at(-1)?.thinkingSteps?.length,
    () => chatStore.messages.at(-1)?.warnings?.length,
    () => chatStore.messages.at(-1)?.interrupted,
    () => chatStore.messages.at(-1)?.isStreaming,
  ],
  ([content], [previous]) => {
    const message = chatStore.messages.at(-1)
    if (!atBottom.value) {
      if (content && content !== previous) hasNewContent.value = true
      return
    }
    scrollToBottom(!!content && !previous && !message?.fromHistory && message?.role === 'assistant')
  },
)
watch(
  () => chatStore.messages.at(-1)?.questionnaire?.questionnaire_id,
  (id) => {
    if (!id) return
    if (atBottom.value) scrollToBottom(true)
    else hasNewContent.value = true
  },
)
// 清空和切换会话会替换消息数组，流式更新只修改当前数组。
watch(
  () => chatStore.messages,
  () => {
    followLatest()
    preview.value?.close()
    composer.value?.reset()
    triageSuggestion.value = ''
  },
)

onMounted(() => {
  // 键盘和输入区高度变化时，只跟随原本就在末尾的对话。
  if (messagesContainer.value && typeof ResizeObserver !== 'undefined') {
    viewportObserver = new ResizeObserver(() => {
      if (atBottom.value && chatStore.messages.length) scrollToBottom()
      else trackScroll()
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
      tabindex="-1"
      aria-label="对话记录"
      role="region"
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
        class="welcome min-h-full flex flex-col items-center justify-center text-slate-400 px-4 py-4 sm:py-6"
      >
        <div
          class="welcome-icon size-14 mb-3 sm:size-20 sm:mb-5 rounded-full bg-blue-50 flex items-center justify-center"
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
        <section
          v-if="!initialQuestion && !composer?.hasDraft"
          aria-label="示例问题"
          class="mt-4 sm:mt-7 max-w-3xl w-full"
        >
          <h3 class="mb-2 text-xs font-medium text-slate-500">点选示例，直接提问</h3>
          <div class="grid gap-2 sm:grid-cols-3">
            <button
              v-for="{ topic, question } in examples"
              :key="topic"
              type="button"
              @click="handleSend(question)"
              class="flex min-h-11 items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-left text-sm text-slate-700 shadow-sm hover:border-blue-300 hover:text-blue-700 sm:block sm:py-3"
            >
              <span class="shrink-0 text-xs font-semibold text-blue-700 sm:mb-1 sm:block">{{
                topic
              }}</span>
              <span class="text-balance">{{ question }}</span>
            </button>
          </div>
        </section>
        <button
          type="button"
          class="mt-3 sm:mt-4 flex w-full max-w-3xl items-center justify-between gap-2 sm:gap-4 rounded-xl border border-amber-200 bg-amber-50 px-3 py-2.5 sm:px-4 sm:py-3 text-left transition hover:border-amber-300 hover:bg-amber-100/70"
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
          :data-latest-reply="
            msg.role === 'assistant' && index === chatStore.messages.length - 1 ? '' : undefined
          "
          :message="msg"
          @preview-image="previewImage"
          @retry="retryAnswer"
          :allow-followup="!composer?.hasDraft"
          @followup="composer?.prepareFollowup($event)"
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
      v-model:answer-style="chatStore.answerStyle"
      class="shrink-0"
      :disabled="chatStore.loadingHistory || historyFailed || chatStore.checkingRetry"
      :streaming="chatStore.isStreaming"
      :initial-value="initialQuestion"
      @stop="chatStore.stopGenerating"
      @send="handleSend"
    >
      <template #reading>
        <button
          v-if="!atBottom && chatStore.messages.length"
          type="button"
          class="ml-auto flex min-h-8 items-center gap-1 whitespace-nowrap rounded-full border border-blue-200 bg-blue-50 px-2 text-xs font-medium text-blue-800 hover:bg-blue-100 focus-visible:outline-2"
          @click="jumpToLatest"
        >
          <svg
            aria-hidden="true"
            class="size-4"
            viewBox="0 0 20 20"
            fill="none"
            stroke="currentColor"
          >
            <path
              d="M10 3v13m-6-6 6 6 6-6"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
          {{ hasNewContent ? '查看新内容' : '回到底部' }}
        </button>
      </template>
    </ChatInput>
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
@container conversation (max-height: 460px) {
  .welcome-icon {
    display: none;
  }
}
@container conversation (max-height: 400px) {
  .welcome {
    padding-block: 6px;
  }
  .welcome section {
    margin-top: 6px;
  }
}
</style>
