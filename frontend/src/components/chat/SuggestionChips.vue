<script setup lang="ts">
defineProps<{
  suggestions: string[]
}>()

const emit = defineEmits<{
  select: [suggestion: string]
}>()
</script>

<template>
  <div class="flex flex-wrap gap-2">
    <button
      v-for="(s, i) in suggestions"
      :key="i"
      type="button"
      @click="emit('select', s)"
      class="min-h-10 max-w-full wrap-anywhere text-left text-sm px-3 py-2 bg-blue-50 text-blue-800 rounded-xl hover:bg-blue-100 transition border border-blue-200"
    >
      {{ s }}
    </button>
  </div>
</template>
