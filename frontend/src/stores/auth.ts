import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import { localTask, stageContext } from '../utils/privateStorage'
import * as authApi from '../api/auth'
import type { AuthUser } from '../api/auth'

export const useAuthStore = defineStore('auth', () => {
  const user = ref<AuthUser | null>(null)
  const initialized = ref(false)
  const loading = ref(false)
  const error = ref<string | null>(null)

  const isAuthenticated = computed(() => user.value !== null)
  const isAdmin = computed(() => user.value?.role === 'admin')
  // 账号能否进入 O 端；当前展示哪个端由路由决定，见 composables/usePortal.ts
  const canAccessOPortal = computed(() => isAdmin.value)

  let restoring: Promise<void> | null = null
  async function restore() {
    if (initialized.value) return
    if (!restoring) {
      restoring = authApi
        .getCurrentUser()
        .then((value) => {
          if (!initialized.value) user.value = value
        })
        .catch(() => {
          if (!initialized.value) user.value = null
        })
        .finally(() => {
          initialized.value = true
          restoring = null
        })
    }
    await restoring
  }

  function clearPrivateContext() {
    stageContext()
    localTask(null)
  }

  async function login(username: string, password: string) {
    loading.value = true
    error.value = null
    try {
      user.value = await authApi.login(username.trim(), password)
      clearPrivateContext()
      initialized.value = true
      return true
    } catch (err: unknown) {
      user.value = null
      const status = (err as { response?: { status?: number } })?.response?.status
      if (status === 401 || status === 422) error.value = '账号或密码错误'
      else if (status === 429) error.value = '登录尝试过于频繁，请稍后再试'
      else error.value = '暂时无法登录，请稍后再试'
      return false
    } finally {
      loading.value = false
    }
  }

  async function logout() {
    if (loading.value) return false
    loading.value = true
    error.value = null
    try {
      await authApi.logout()
      clear()
      return true
    } catch {
      if (!isAuthenticated.value) return true
      error.value = '未能退出登录，请检查网络后重试。'
      return false
    } finally {
      loading.value = false
    }
  }

  function clear() {
    clearPrivateContext()
    user.value = null
    initialized.value = true
    error.value = null
  }

  return {
    user,
    initialized,
    loading,
    error,
    isAuthenticated,
    isAdmin,
    canAccessOPortal,
    restore,
    login,
    logout,
    clear,
  }
})
