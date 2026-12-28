<script setup lang="ts">
import { ref, computed, watch, onBeforeUnmount } from 'vue'
import { uploadImage, validateImage } from '../../api/image'

import { DEFAULT_EFFORT, effortOptions, type ReasoningEffort } from '../../utils/reasoningEffort'
import { answerStyles } from '../../utils/answerStyle'
import type { AnswerStyle } from '../../types'

const effort = defineModel<ReasoningEffort>('effort', { default: DEFAULT_EFFORT })
const answerStyle = defineModel<AnswerStyle>('answerStyle', { default: 'auto' })
const effortHint = computed(() => effortOptions.find((item) => item.value === effort.value)?.hint)

const emit = defineEmits<{
  send: [question: string, images?: string[]]
  stop: []
}>()

const props = defineProps<{
  disabled?: boolean
  streaming?: boolean
  initialValue?: string
}>()

interface ImageItem {
  file: File
  preview: string
  uploading: boolean
  url?: string
  error?: string
}

const input = ref(props.initialValue || '')
watch(
  () => props.initialValue,
  (value) => {
    if (value && !input.value) input.value = value
  },
)
const selectedImages = ref<ImageItem[]>([])
const imageInputRef = ref<HTMLInputElement | null>(null)
const dragOver = ref(false)

const hasImages = computed(() => selectedImages.value.length > 0)
const canSend = computed(
  () =>
    !props.disabled &&
    !props.streaming &&
    (!!input.value.trim() || hasImages.value) &&
    selectedImages.value.every((img) => img.url && !img.uploading && !img.error),
)
const imageError = computed(() => selectedImages.value.find((image) => image.error)?.error)

function triggerImageSelect() {
  imageInputRef.value?.click()
}

function handleImageSelect(e: Event) {
  const el = e.target as HTMLInputElement
  if (el.files) {
    addImages(Array.from(el.files))
    el.value = ''
  }
}

function handlePaste(e: ClipboardEvent) {
  const clipboardData = e.clipboardData
  const items = clipboardData?.items
  if (!items) return
  const imageFiles: File[] = []
  for (const item of Array.from(items)) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile()
      if (file) imageFiles.push(file)
    }
  }
  if (imageFiles.length > 0) {
    e.preventDefault()
    addImages(imageFiles)
  }
}

function handleDrop(e: DragEvent) {
  dragOver.value = false
  const files = e.dataTransfer?.files
  if (files) {
    const imageFiles = Array.from(files).filter((f) => f.type.startsWith('image/'))
    if (imageFiles.length > 0) addImages(imageFiles)
  }
}

function addImages(files: File[]) {
  if (props.disabled || props.streaming) return
  for (const file of files) {
    // 限制最多 5 张
    if (selectedImages.value.length >= 5) break
    const error = validateImage(file)
    const preview = URL.createObjectURL(file)
    const item: ImageItem = { file, preview, uploading: false, error: error || undefined }
    selectedImages.value.push(item)
    if (!error) {
      uploadSingle(selectedImages.value[selectedImages.value.length - 1])
    }
  }
}

async function uploadSingle(item: ImageItem) {
  item.uploading = true
  try {
    const result = await uploadImage(item.file)
    item.url = result.url
  } catch (e: unknown) {
    const msg = e instanceof Error ? e.message : '上传失败'
    item.error = msg
  } finally {
    item.uploading = false
  }
}

function removeImage(index: number) {
  URL.revokeObjectURL(selectedImages.value[index].preview)
  selectedImages.value.splice(index, 1)
}

function clearImages() {
  for (const img of selectedImages.value) URL.revokeObjectURL(img.preview)
  selectedImages.value = []
}

onBeforeUnmount(clearImages)

function reset() {
  input.value = ''
  clearImages()
}

const textarea = ref<HTMLElement>()
const hasDraft = computed(() => !!input.value.trim() || hasImages.value || !!props.initialValue)

function prepareFollowup(question: string) {
  if (hasDraft.value || props.disabled || props.streaming) return
  input.value = question
  textarea.value?.focus()
}

defineExpose({ reset, hasDraft, prepareFollowup })

function handleSend() {
  if (!canSend.value) return
  const q = input.value.trim()
  const urls = selectedImages.value.map((item) => item.url!)
  emit('send', q || '请帮我分析这张图片', urls.length > 0 ? urls : undefined)

  reset()
}

function handleKeydown(e: KeyboardEvent) {
  if (e.isComposing || e.keyCode === 229) return
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    handleSend()
  }
}
</script>

<template>
  <div
    class="composer relative min-w-0 rounded-t-2xl border border-slate-200/80 bg-white px-3 py-2.5 shadow-design-md lg:p-4"
    @dragover.prevent="dragOver = true"
    @dragleave.prevent="dragOver = false"
    @drop.prevent="handleDrop"
  >
    <p v-if="imageError" class="mx-auto mb-1 max-w-3xl text-xs text-red-700" role="alert">
      {{ imageError }}，请移除失败的图片后重试。
    </p>
    <!-- 图片预览区 -->
    <div v-if="hasImages" class="mb-2 flex max-w-3xl overflow-x-auto gap-2 mx-auto lg:mb-3">
      <div
        v-for="(img, idx) in selectedImages"
        :key="img.preview"
        class="image-preview relative size-16 rounded-lg border border-slate-200 overflow-hidden shrink-0"
      >
        <img :src="img.preview" class="w-full h-full object-cover" alt="预览" />
        <!-- 上传中遮罩 -->
        <div
          v-if="img.uploading"
          class="absolute inset-0 bg-black/40 flex items-center justify-center"
        >
          <svg class="w-5 h-5 text-white animate-spin" fill="none" viewBox="0 0 24 24">
            <circle
              class="opacity-25"
              cx="12"
              cy="12"
              r="10"
              stroke="currentColor"
              stroke-width="4"
            />
            <path
              class="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
            />
          </svg>
        </div>
        <!-- 错误标记 -->
        <div
          v-if="img.error"
          class="absolute inset-0 bg-red-500/80 flex items-center justify-center text-white text-[10px] p-1 text-center leading-tight"
          :title="img.error"
        >
          失败
        </div>
        <!-- 删除按钮 -->
        <button
          @click="removeImage(idx)"
          class="absolute top-0.5 right-0.5 flex size-7 items-center justify-center rounded-full bg-black/60 text-white hover:bg-black/80 transition"
          title="移除图片"
        >
          <svg class="size-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path
              stroke-linecap="round"
              stroke-linejoin="round"
              stroke-width="3"
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </button>
      </div>
    </div>

    <div class="effort-bar mx-auto mb-2 flex flex-wrap max-w-3xl items-center gap-1.5 sm:gap-2">
      <label
        :title="effortHint"
        class="relative flex min-h-8 shrink-0 cursor-pointer items-center gap-1.5 rounded-full border border-blue-100 bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700 focus-within:ring-2 focus-within:ring-blue-400"
      >
        <svg
          aria-hidden="true"
          class="size-4"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="1.7"
          stroke-linecap="round"
        >
          <path d="M3 7h4m4 0h10M3 17h10m4 0h4" />
          <circle cx="9" cy="7" r="2.5" />
          <circle cx="15" cy="17" r="2.5" />
        </svg>
        <span>推理<span class="hidden sm:inline">强度</span></span>
        <span class="font-semibold">{{
          effortOptions.find((item) => item.value === effort)?.label
        }}</span>
        <svg
          aria-hidden="true"
          class="size-3"
          viewBox="0 0 12 12"
          fill="none"
          stroke="currentColor"
          stroke-width="1.5"
        >
          <path d="m2 4 4 4 4-4" />
        </svg>
        <select
          v-model="effort"
          aria-label="推理强度"
          :aria-description="effortHint"
          :disabled="disabled || streaming"
          class="absolute inset-0 h-full w-full cursor-pointer text-base opacity-0 disabled:cursor-not-allowed"
        >
          <option v-for="item in effortOptions" :key="item.value" :value="item.value">
            {{ item.label }}{{ item.value === DEFAULT_EFFORT ? '（默认）' : '' }}
          </option>
        </select>
      </label>
      <label
        title="回答篇幅"
        class="relative flex min-h-8 shrink-0 items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2 text-xs font-medium text-slate-700 focus-within:ring-2 focus-within:ring-blue-400"
      >
        <span>篇幅</span><span>{{ answerStyles[answerStyle] }}</span>
        <svg
          aria-hidden="true"
          class="size-3"
          viewBox="0 0 12 12"
          fill="none"
          stroke="currentColor"
          stroke-width="1.5"
        >
          <path d="m2 4 4 4 4-4" />
        </svg>
        <select
          v-model="answerStyle"
          aria-label="回答篇幅"
          :disabled="disabled || streaming"
          class="absolute inset-0 h-full w-full cursor-pointer text-base opacity-0 disabled:cursor-not-allowed"
        >
          <option v-for="(label, value) in answerStyles" :key="value" :value="value">
            {{ label }}{{ value === 'auto' ? '（默认）' : '' }}
          </option>
        </select>
      </label>
      <span class="hidden min-w-0 flex-1 truncate text-xs text-slate-500 sm:block">{{
        effortHint
      }}</span>
      <slot name="reading" />
    </div>
    <!-- 输入区域 -->
    <div class="flex min-w-0 max-w-3xl items-end gap-2 mx-auto sm:gap-3">
      <!-- 图片选择按钮 -->
      <button
        @click="triggerImageSelect"
        :disabled="disabled || streaming"
        class="shrink-0 size-11 rounded-xl border border-slate-300 text-slate-500 flex items-center justify-center hover:border-blue-300 hover:bg-blue-50 hover:text-blue-600 disabled:opacity-50 transition"
        title="添加图片"
      >
        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="2"
            d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"
          />
        </svg>
      </button>

      <input
        ref="imageInputRef"
        type="file"
        accept="image/jpeg,image/png,image/gif,image/webp"
        multiple
        class="hidden"
        @change="handleImageSelect"
      />

      <textarea
        ref="textarea"
        v-model="input"
        @keydown="handleKeydown"
        @paste="handlePaste"
        :disabled="disabled"
        aria-label="咨询内容"
        :placeholder="streaming ? '可以先写下追问…' : '请输入健康问题…'"
        enterkeyhint="send"
        rows="1"
        class="min-w-0 min-h-11 max-h-28 flex-1 field-sizing-content resize-none rounded-xl border border-slate-300 px-3 py-2 text-base leading-6 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500 disabled:bg-slate-100 disabled:cursor-not-allowed"
      />

      <button
        v-if="streaming"
        type="button"
        class="shrink-0 size-11 rounded-xl bg-blue-600 text-white flex items-center justify-center shadow-design-sm hover:bg-blue-700 transition-colors"
        title="停止生成"
        aria-label="停止生成"
        @click="$emit('stop')"
      >
        <svg class="size-5" aria-hidden="true" fill="currentColor" viewBox="0 0 20 20">
          <rect x="3" y="3" width="14" height="14" rx="2" />
        </svg>
      </button>
      <button
        v-else
        @click="handleSend"
        :disabled="!canSend"
        class="shrink-0 size-11 rounded-xl bg-gradient-to-br from-blue-600 to-blue-500 text-white flex items-center justify-center shadow-design-sm hover:from-blue-500 hover:to-blue-400 hover:shadow-design-md disabled:from-slate-300 disabled:to-slate-300 disabled:shadow-none disabled:cursor-not-allowed transition-all"
        title="发送"
      >
        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path
            stroke-linecap="round"
            stroke-linejoin="round"
            stroke-width="2"
            d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"
          />
        </svg>
      </button>
    </div>

    <!-- 拖拽覆盖层 -->
    <div
      v-if="dragOver"
      class="absolute inset-0 z-10 flex items-center justify-center rounded-t-2xl border-2 border-dashed border-blue-400 bg-blue-50/90 pointer-events-none"
    >
      <span class="text-blue-500 text-sm font-medium">释放以添加图片</span>
    </div>
  </div>
</template>

<style scoped>
@media (max-width: 420px) {
  .effort-bar label {
    padding-inline: 6px;
    gap: 3px;
  }
  .effort-bar label > svg.size-4 {
    display: none;
  }
}

/* 横屏键盘弹出后，预览和多行草稿也要给发送按钮留出空间。 */
@container conversation (max-height: 230px) {
  .composer {
    padding-block: 4px;
  }
  .effort-bar {
    margin-bottom: 2px;
  }
  .image-preview {
    width: 40px;
    height: 40px;
  }
  textarea {
    max-height: clamp(44px, 100cqh - 118px, 68px);
  }
}
</style>
