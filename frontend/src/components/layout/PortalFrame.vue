<script setup lang="ts">
import { onBeforeUnmount, ref, useTemplateRef } from 'vue'
import { useRouter } from 'vue-router'
import { useVisualViewport } from '../../composables/useVisualViewport'
import type { Portal } from '../../api/auth'
import AppHeader from './AppHeader.vue'

defineProps<{ portal: Portal }>()
const { viewportStyle, keyboardOpen } = useVisualViewport()
const menu = useTemplateRef('menu')
const desktopQuery = window.matchMedia?.('(min-width: 64rem)')
const desktop = ref(desktopQuery?.matches ?? false)

function closeMenu() {
  if (menu.value?.open) menu.value.close()
}

function resizeMenu() {
  closeMenu()
  desktop.value = desktopQuery.matches
}

desktopQuery?.addEventListener('change', resizeMenu)
// 同一页面的新建会话也会触发导航，抽屉同样需要关闭。
const removeHook = useRouter().afterEach(closeMenu)
onBeforeUnmount(() => {
  desktopQuery?.removeEventListener('change', resizeMenu)
  removeHook()
})
</script>

<template>
  <div
    class="portal-frame fixed inset-x-0 top-0 flex min-h-0 overflow-hidden bg-white"
    :class="{ 'keyboard-open': keyboardOpen }"
    :style="viewportStyle"
    :data-portal="portal"
  >
    <div v-if="desktop" class="shrink-0"><slot name="sidebar" /></div>
    <dialog
      v-else
      ref="menu"
      aria-label="导航菜单"
      class="portal-menu m-0 h-full max-h-full max-w-full overflow-y-auto bg-slate-900 text-white backdrop:bg-slate-900/40"
      @click.self="closeMenu"
    >
      <button
        aria-label="关闭菜单"
        type="button"
        class="absolute right-1 top-3 z-10 flex size-11 items-center justify-center rounded-lg text-slate-300"
        @click="closeMenu"
      >
        <svg
          class="size-5"
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
          aria-hidden="true"
        >
          <path stroke-linecap="round" stroke-width="2" d="M6 6l12 12M18 6 6 18" />
        </svg>
      </button>
      <slot name="sidebar" />
    </dialog>
    <div class="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
      <AppHeader @open-menu="menu?.showModal()" />
      <main
        class="min-h-0 min-w-0 flex-1 overflow-hidden"
        :class="portal === 'o' ? 'surface-page-o' : 'surface-page'"
      >
        <router-view />
      </main>
      <slot v-if="!desktop && !keyboardOpen" name="navigation" />
    </div>
  </div>
</template>

<style scoped>
.portal-frame {
  height: 100%;
  height: 100dvh;
  padding: env(safe-area-inset-top, 0px) env(safe-area-inset-right, 0px)
    env(safe-area-inset-bottom, 0px) env(safe-area-inset-left, 0px);
}
.keyboard-open {
  padding-bottom: 0;
}
.portal-menu {
  padding: env(safe-area-inset-top, 0px) 0 env(safe-area-inset-bottom, 0px)
    env(safe-area-inset-left, 0px);
}
.portal-menu > button {
  top: calc(0.75rem + env(safe-area-inset-top, 0px));
}
</style>
