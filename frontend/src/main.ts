import { createApp } from 'vue'
import { createPinia } from 'pinia'
import router from './router'
import App from './App.vue'
import './style.css'
import api from './api/client'
import { SESSION_EXPIRED } from './api/sessionFetch'
import { useAuthStore } from './stores/auth'

const app = createApp(App)
const pinia = createPinia()
app.use(pinia)

function expireSession() {
  const auth = useAuthStore(pinia)
  if (!auth.isAuthenticated) return
  auth.clear()
  if (router.currentRoute.value.name !== 'Login') {
    void router.replace({
      name: 'Login',
      query: { redirect: router.currentRoute.value.fullPath },
    })
  }
}

window.addEventListener(SESSION_EXPIRED, expireSession)
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const isAuthRequest = ['/auth/me', '/auth/login'].includes(error?.config?.url)
    if (error?.response?.status === 401 && !isAuthRequest) expireSession()
    return Promise.reject(error)
  },
)

app.use(router)
app.mount('#app')
