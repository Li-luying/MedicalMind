<script setup lang="ts">
import CSidebar from './CSidebar.vue'
import PortalFrame from './PortalFrame.vue'

const tabs = [
  { to: '/chat', label: '问健康' },
  { to: '/triage', label: '自测' },
  { to: '/knowledge', label: '知识' },
  { to: '/reports', label: '报告' },
  { to: '/personal', label: '我的' },
]
</script>

<template>
  <PortalFrame portal="c">
    <template #sidebar><CSidebar /></template>
    <template #navigation>
      <nav
        class="grid h-14 shrink-0 grid-cols-5 border-t border-slate-200 bg-white"
        aria-label="用户端主导航"
      >
        <router-link
          v-for="item in tabs"
          :key="item.to"
          :to="item.to"
          class="flex items-center justify-center px-1 text-xs"
          :class="
            $route.path.startsWith(item.to) ? 'font-semibold text-blue-700' : 'text-slate-600'
          "
          >{{ item.label }}</router-link
        >
      </nav>
    </template>
  </PortalFrame>
</template>
