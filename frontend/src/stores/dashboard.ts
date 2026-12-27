import { defineStore } from 'pinia'
import { ref } from 'vue'
import { useLatestRequest } from '../composables/useLatestRequest'
import { getDashboardStats } from '../api/dashboard'
import type { DashboardStats } from '../types'

export const useDashboardStore = defineStore('dashboard', () => {
  const stats = ref<DashboardStats | null>(null)
  const { loading, error, run } = useLatestRequest('加载仪表盘数据失败')

  function fetchStats() {
    return run(getDashboardStats, (data) => {
      stats.value = data
    })
  }

  return { stats, loading, error, fetchStats }
})
