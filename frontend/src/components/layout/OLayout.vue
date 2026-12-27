<script setup lang="ts">
import OSidebar from './OSidebar.vue'
import PortalFrame from './PortalFrame.vue'
</script>

<template>
  <PortalFrame portal="o">
    <template #sidebar><OSidebar /></template>
  </PortalFrame>
</template>
