<script setup lang="ts">
import { ref, computed, onMounted, onUnmounted, watch, nextTick } from 'vue'
import type { Citation } from '../../types'
import OriginalSourceLink from './OriginalSourceLink.vue'
import { originalSource } from '../../utils/citationDisplay'

const props = defineProps<{
  citations: Citation[]
  refNumbers: number[]
  anchorEl: HTMLElement | null
}>()

const labels = new Map([
  ['clinical_guideline', '临床指南'],
  ['disease_classification', '疾病分类'],
  ['lifestyle', '健康科普'],
  ['general', '医学知识'],
])

const emit = defineEmits<{
  close: []
}>()

const popoverRef = ref<HTMLElement | null>(null)
const popTop = ref(0)
const popLeft = ref(0)
const popVisible = ref(false)

const matchedCitations = computed(() => {
  return props.refNumbers
    .map((n) => props.citations.find((c) => c.index === n))
    .filter(Boolean) as Citation[]
})

function recalcPosition() {
  if (!props.anchorEl || !popoverRef.value) return
  const rect = props.anchorEl.getBoundingClientRect()
  const { offsetWidth: width, offsetHeight: height } = popoverRef.value
  const below = rect.bottom + 6
  const top = below + height < window.innerHeight - 8 ? below : rect.top - height - 6
  popTop.value = Math.max(8, Math.min(top, window.innerHeight - height - 8))
  popLeft.value = Math.max(8, Math.min(rect.left - 100, window.innerWidth - width - 8))
}

let recalcTimer: ReturnType<typeof setTimeout> | null = null
function onScrollOrResize() {
  if (!recalcTimer) {
    recalcTimer = setTimeout(() => {
      recalcPosition()
      recalcTimer = null
    }, 0)
  }
}

function handleClickOutside(e: MouseEvent) {
  const target = e.target as Node
  // 点击 anchor 本身不关闭
  if (props.anchorEl?.contains(target)) return
  if (popoverRef.value && !popoverRef.value.contains(target)) {
    emit('close')
  }
}

watch(
  () => props.anchorEl,
  (el) => {
    if (el) {
      nextTick(() => {
        recalcPosition()
        popVisible.value = true
        popoverRef.value?.focus({ preventScroll: true })
      })
    } else {
      popVisible.value = false
    }
  },
  { immediate: true },
)

onMounted(() => {
  document.addEventListener('keydown', onKey)
  document.addEventListener('pointerdown', handleClickOutside, true)
  window.addEventListener('scroll', onScrollOrResize, true)
  window.addEventListener('resize', onScrollOrResize)
})

onUnmounted(() => {
  if (recalcTimer !== null) clearTimeout(recalcTimer)
  document.removeEventListener('keydown', onKey)
  document.removeEventListener('pointerdown', handleClickOutside, true)
  window.removeEventListener('scroll', onScrollOrResize, true)
  window.removeEventListener('resize', onScrollOrResize)
})

function close() {
  props.anchorEl?.focus({ preventScroll: true })
  emit('close')
}
function onKey(event: KeyboardEvent) {
  if (event.key === 'Escape') close()
}

defineExpose({ popoverRef })
</script>

<template>
  <Teleport to="body">
    <div
      v-if="matchedCitations.length"
      ref="popoverRef"
      role="dialog"
      aria-label="引用来源"
      tabindex="-1"
      class="citation-popover fixed z-50 bg-white rounded-xl shadow-xl border border-slate-200 p-4 w-[calc(100vw-1rem)] max-w-md max-h-[65dvh] overflow-y-auto wrap-anywhere transition-opacity duration-150"
      :style="{
        top: `${popTop}px`,
        left: `${popLeft}px`,
        opacity: popVisible ? 1 : 0,
        pointerEvents: popVisible ? 'auto' : 'none',
      }"
    >
      <div class="flex items-center justify-between mb-2">
        <span class="text-xs font-semibold text-slate-500 uppercase tracking-wide">引用来源</span>
        <button type="button" class="min-h-9 px-2 text-sm text-blue-700" @click="close">
          关闭
        </button>
      </div>
      <div
        v-for="cite in matchedCitations"
        :key="cite.index"
        class="py-2 first:pt-0 border-b border-slate-100 last:border-0"
      >
        <div class="flex items-center gap-2 mb-1">
          <span class="text-xs font-bold text-blue-600 bg-blue-50 px-1.5 py-0.5 rounded"
            >[{{ cite.index }}]</span
          >
          <span class="text-xs text-slate-600">{{ cite.filename || cite.source }}</span>
        </div>
        <div
          class="text-sm text-slate-700 leading-relaxed mb-1.5 max-h-48 overflow-y-auto bg-slate-50 rounded-md p-2 whitespace-pre-wrap break-words"
        >
          {{ cite.content || cite.snippet || cite.filename }}
        </div>
        <div class="flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-600">
          <span v-if="cite.disease">主题为{{ cite.disease }}</span>
          <span v-if="originalSource(cite)">用药资料</span>
          <span v-else-if="cite.type">{{ labels.get(cite.type) || cite.type }}</span>
          <span v-if="cite.filename && cite.source" class="break-all">{{ cite.source }}</span>
        </div>
        <OriginalSourceLink :citation="cite" />
      </div>
    </div>
  </Teleport>
</template>
