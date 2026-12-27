<script setup lang="ts">
import { ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuthStore } from '../stores/auth'

const auth = useAuthStore()
const route = useRoute()
const router = useRouter()
const username = ref('')
const password = ref('')
const showPassword = ref(false)

function destination(): string {
  const redirect = route.query.redirect
  if (
    typeof redirect === 'string' &&
    redirect.startsWith('/') &&
    !redirect.startsWith('//') &&
    !redirect.includes('\\')
  ) {
    const target = router.resolve(redirect)
    if (target.meta.requiresAuth && (!target.meta.requiresAdmin || auth.isAdmin)) return target.href
  }
  return auth.isAdmin ? '/o/dashboard' : '/chat'
}

async function handleLogin() {
  if (auth.loading || !username.value.trim() || !password.value) return
  const success = await auth.login(username.value, password.value)
  password.value = ''
  showPassword.value = false
  if (!success) return
  // 在新页面恢复 Cookie 会话，避免沿用上一位用户的内存数据。
  window.location.replace(destination())
}
</script>

<template>
  <main class="h-full overflow-y-auto bg-gradient-to-br from-blue-50 via-slate-50 to-teal-50">
    <div class="flex min-h-full items-center justify-center px-5 py-8">
      <section
        aria-labelledby="login-title"
        class="surface-card w-full max-w-[400px] rounded-2xl border p-6 shadow-design-lg sm:p-9"
      >
        <div class="mb-7 flex items-center gap-3">
          <div
            aria-hidden="true"
            class="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-600 text-white shadow-design-sm"
          >
            <svg
              viewBox="0 0 24 24"
              width="28"
              height="28"
              fill="none"
              stroke="currentColor"
              stroke-width="2.25"
              stroke-linecap="round"
              stroke-linejoin="round"
            >
              <path d="M2 12h5l3-8 4 16 3-8h5" />
            </svg>
          </div>
          <h1 id="login-title" class="text-xl font-semibold tracking-tight text-slate-900">
            登录 MedicalMind
          </h1>
        </div>
        <form class="space-y-5" @submit.prevent="handleLogin">
          <div>
            <label for="username" class="mb-2 block text-sm font-medium text-slate-700">账号</label>
            <input
              id="username"
              v-model.trim="username"
              name="username"
              autocomplete="username"
              autocapitalize="none"
              spellcheck="false"
              autofocus
              required
              maxlength="64"
              pattern="[A-Za-z0-9_\-]+"
              placeholder="请输入账号"
              :readonly="auth.loading"
              class="w-full rounded-lg border border-slate-300 px-3 py-2.5 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100"
            />
          </div>
          <div>
            <label for="password" class="mb-2 block text-sm font-medium text-slate-700">密码</label>
            <div class="relative">
              <input
                id="password"
                v-model="password"
                name="password"
                :type="showPassword ? 'text' : 'password'"
                autocomplete="current-password"
                required
                maxlength="256"
                placeholder="请输入密码"
                :readonly="auth.loading"
                class="w-full rounded-lg border border-slate-300 px-3 py-2.5 pr-16 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-100"
              />
              <button
                type="button"
                :aria-label="showPassword ? '隐藏密码' : '显示密码'"
                class="absolute inset-y-0 right-0 rounded-lg px-3 text-sm font-medium text-blue-700 hover:text-blue-900"
                @click="showPassword = !showPassword"
              >
                {{ showPassword ? '隐藏' : '显示' }}
              </button>
            </div>
          </div>
          <p v-if="auth.error" role="alert" class="text-sm text-red-600">{{ auth.error }}</p>
          <button
            type="submit"
            :disabled="auth.loading || !username.trim() || !password"
            class="w-full rounded-lg bg-blue-600 py-3 font-medium text-white shadow-design-sm transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 disabled:shadow-none"
          >
            {{ auth.loading ? '登录中…' : '登录' }}
          </button>
        </form>
      </section>
    </div>
  </main>
</template>
