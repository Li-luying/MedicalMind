import { defineStore } from 'pinia'
import { ref } from 'vue'
import type { KnowledgeCenterItem, KnowledgeDocumentPreview } from '../types'
import {
  continueKnowledgeChat,
  getKnowledgeCategories,
  getKnowledgePreview,
  searchKnowledge,
} from '../api/knowledge'
import { useLatestRequest } from '../composables/useLatestRequest'
import { getHealthTask } from '../api/tasks'

export const useKnowledgeCenterStore = defineStore('knowledge-center', () => {
  const query = ref('')
  const category = ref('')
  const results = ref<KnowledgeCenterItem[]>([])
  const categories = ref<Array<{ key: string; label: string; description: string }>>([])
  const searchId = ref('')
  const preview = ref<KnowledgeDocumentPreview | null>(null)
  const { loading, error, run, invalidate } = useLatestRequest('检索操作失败，请重试')

  function clearResults() {
    searchId.value = ''
    results.value = []
    preview.value = null
  }

  async function loadCategories() {
    try {
      categories.value = await getKnowledgeCategories()
    } catch {
      // 分类加载失败时仍允许使用全文搜索。
      categories.value = []
    }
  }

  function search() {
    const text = query.value.trim()
    if (!text) return
    clearResults()
    return run(
      () =>
        searchKnowledge({
          query: text,
          filter_type: category.value || undefined,
          top_k: 8,
        }),
      (data) => {
        results.value = data.results || []
        searchId.value = data.search_id
      },
    )
  }

  function openPreview(docId: string) {
    preview.value = null
    return run(
      () => getKnowledgePreview(docId),
      (data) => {
        preview.value = data
      },
    )
  }

  function continueChat(docId: string) {
    if (!searchId.value) return
    return run(() => continueKnowledgeChat(searchId.value, [docId]))
  }

  function restore(taskId: string) {
    clearResults()
    return run(
      () => getHealthTask(taskId),
      (task) => {
        if (task.task_type !== 'knowledge_search' || task.status !== 'completed')
          throw new Error('知识搜索记录不可用，请重新检索')
        query.value = String(task.result.query || task.input_snapshot.query || '')
        category.value = String(task.result.category || task.input_snapshot.category || '')
        searchId.value = task.task_id
        const sources = Array.isArray(task.result.sources) ? task.result.sources : []
        results.value = sources.map((source) => {
          const item = source as Record<string, unknown>
          return {
            id: String(item.doc_id || ''),
            content: String(item.snippet || ''),
            score: Number(item.score || 0),
            metadata: {
              doc_id: String(item.doc_id || ''),
              source: String(item.source || ''),
              filename: String(item.title || ''),
              type: String(item.type || ''),
              published_at: item.published_at,
              reviewed_at: item.reviewed_at,
              applicable_population: item.applicable_population,
            },
          }
        })
      },
    )
  }

  return {
    query,
    category,
    results,
    categories,
    searchId,
    preview,
    loading,
    error,
    loadCategories,
    search,
    openPreview,
    continueChat,
    restore,
    invalidate,
  }
})
