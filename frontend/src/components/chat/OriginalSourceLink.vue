<script setup lang="ts">
import { computed } from 'vue'
import type { Citation } from '../../types'
import { originalSource } from '../../utils/citationDisplay'

const props = defineProps<{ citation: Citation }>()
const original = computed(() => originalSource(props.citation))
</script>

<template>
  <a
    v-if="original"
    :href="original.url"
    class="inline-flex min-h-10 items-center gap-1 rounded-md text-sm font-medium text-blue-700 underline underline-offset-4 hover:text-blue-900 focus-visible:outline-2"
    target="_blank"
    rel="noopener noreferrer"
    referrerpolicy="no-referrer"
  >
    查看 {{ original.publisher }} 英文原文
    <span class="sr-only">（在新窗口打开）</span>
    <svg class="size-4" aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor">
      <path
        d="M7 5H4v11h11v-3M9 11l7-7m-6 0h6v6"
        stroke-width="1.6"
        stroke-linecap="round"
        stroke-linejoin="round"
      />
    </svg>
  </a>
</template>
