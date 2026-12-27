import { ref } from 'vue'

export function requestMessage(reason: unknown, fallback: string) {
  const response = (
    reason as { response?: { status?: number; data?: { detail?: unknown } } } | null
  )?.response
  if (response?.status === 413) return '上传文件过大，请缩小后再试'
  if (response?.status === 422) return '请检查填写的内容后重试'
  const detail = response?.data?.detail
  if (typeof detail === 'string' && detail) return detail
  if (!response && reason instanceof Error && reason.name !== 'AxiosError')
    return reason.message || fallback
  return fallback
}

// 一个页面可以先后发出多个请求。只有最新请求可以写入内容、错误或加载状态。
export function useLatestRequest(fallback: string) {
  const loading = ref(false)
  const error = ref<string | null>(null)
  let revision = 0

  function invalidate() {
    revision++
    loading.value = false
    error.value = null
  }

  async function run<T>(
    request: () => Promise<T>,
    apply?: (data: T) => void,
    silent = false,
  ): Promise<T | undefined> {
    const id = ++revision
    loading.value = !silent
    error.value = null
    try {
      const data = await request()
      if (id !== revision) return
      apply?.(data)
      return data
    } catch (reason) {
      if (id === revision) error.value = requestMessage(reason, fallback)
    } finally {
      if (id === revision) loading.value = false
    }
  }
  return { loading, error, run, invalidate }
}
