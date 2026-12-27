<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { isAxiosError } from 'axios'
import {
  datasetDetail,
  datasetResources,
  parseDataset,
  saveDataset,
  templateUrl,
  type Category,
  type DatasetResources,
  type DatasetSummary,
  type EvaluationCase,
  type EvaluationCases,
} from '../../api/evaluations'

const props = defineProps<{ baseId?: string }>()
const emit = defineEmits<{ saved: [dataset: DatasetSummary]; close: [] }>()
const sections: { key: Category; label: string }[] = [
  { key: 'routing', label: '路由' },
  { key: 'retrieval', label: '知识库检索' },
  { key: 'multiturn', label: '多轮对话' },
]
const workers = [
  { id: 'consultation_agent', label: '健康咨询' },
  { id: 'diagnostic_agent', label: '诊断分析' },
  { id: 'research_agent', label: '医学研究' },
]
const resources = ref<DatasetResources>()
const title = ref('')
const section = ref<Category>('routing')
const cases = ref<EvaluationCases>({})
const staged = ref<EvaluationCases>()
const error = ref('')
const note = ref('')
const pending = ref(true)
const search = ref('')
const input = ref<HTMLInputElement>()
const docFilter = ref('')
const draftId = ref('')
const question = ref('')
const agents = ref<string[]>([])
const references = ref<string[]>([])
const dimension = ref('指代消解')
const blank = () => ({ content: '', checks: '', keywords: '', judge: false })
const turns = ref([blank(), blank()])
const selected = computed(() => cases.value[section.value] ?? [])
const count = (data: EvaluationCases) =>
  sections.reduce((n, { key }) => n + (data[key]?.length ?? 0), 0)
const total = computed(() => count(cases.value))
const documents = computed(
  () =>
    resources.value?.documents.filter(
      (doc) =>
        !references.value.includes(doc.id) &&
        (doc.title + doc.id).toLowerCase().includes(docFilter.value.trim().toLowerCase()),
    ) ?? [],
)
const titleFor = (id: string) => resources.value?.documents.find((d) => d.id === id)?.title ?? id
const caption = (c: EvaluationCase) => c.question ?? c.query ?? c.turns?.[0]?.content ?? ''
const filtered = computed(() =>
  selected.value.filter((c) =>
    (c.id + ' ' + caption(c)).toLowerCase().includes(search.value.trim().toLowerCase()),
  ),
)
const edited = computed(() => selected.value.find((c) => c.id === draftId.value))
const hasInput = computed(
  () =>
    !!draftId.value ||
    !!question.value.trim() ||
    !!agents.value.length ||
    !!references.value.length ||
    turns.value.some((t) => !!(t.content.trim() || t.keywords.trim() || t.checks.trim())),
)
const disabled = computed(() => pending.value || !resources.value)
const split = (s: string) =>
  s
    .split(/[|\n]/)
    .map((k) => k.trim())
    .filter(Boolean)

function problem(cause: unknown, fallback: string) {
  const detail = isAxiosError(cause) ? cause.response?.data?.detail : undefined
  return typeof detail === 'string' ? detail : fallback
}

function clearForm() {
  draftId.value = ''
  question.value = ''
  agents.value = []
  references.value = []
  dimension.value = '指代消解'
  turns.value = [blank(), blank()]
  docFilter.value = ''
  error.value = ''
}
function switchTo(kind: Category) {
  if (hasInput.value && !window.confirm('切换会舍弃正在填写的这一题，继续吗？')) return
  clearForm()
  section.value = kind
  search.value = ''
  note.value = ''
}

function edit(c: EvaluationCase) {
  if (hasInput.value && !window.confirm('放弃当前未加入的内容并编辑另一题吗？')) return
  clearForm()
  note.value = ''
  draftId.value = c.id
  question.value = c.question ?? c.query ?? ''
  agents.value = [...(c.expected_agents ?? [])]
  references.value = [...(c.expected_doc_ids ?? [])]
  dimension.value = c.dimension ?? '其他'
  if (c.turns)
    turns.value = c.turns.map((t) => ({
      content: t.content,
      checks: t.context_checks?.join('\n') || t.annotation || '',
      keywords: t.expect_context_keywords?.join('|') ?? '',
      judge: !!t.require_judge,
    }))
}

function remove(c: EvaluationCase) {
  cases.value[section.value] = selected.value.filter((r) => r.id !== c.id)
  if (draftId.value === c.id) clearForm()
  note.value = '已从草稿移除 ' + c.id + '，原版本没有变化。'
}

const chosenDoc = ref('')
function pickDocument() {
  const id = chosenDoc.value
  if (id && !references.value.includes(id)) references.value.push(id)
  chosenDoc.value = ''
  docFilter.value = ''
}

function applyEntry(): boolean {
  error.value = ''
  note.value = ''
  if (!resources.value) return false
  const current = edited.value
  let next = selected.value.length + 1
  const prefix = 'custom_' + section.value + '_'
  while (selected.value.some((c) => c.id === prefix + next)) next++
  const id = current?.id ?? prefix + next
  const row: EvaluationCase = { ...current, id }
  const q = question.value.trim()
  if (section.value !== 'multiturn' && !q) error.value = '请填写题目。'
  else if (section.value === 'routing') {
    if (!agents.value.length) error.value = '请选至少一个预期角色。'
    row.question = q
    row.expected_agents = [...agents.value]
    row.expected_mode = agents.value.length === 1 ? 'single_agent' : 'swarm'
  } else if (section.value === 'retrieval') {
    if (!references.value.length) error.value = '请选择至少一份目标文档。'
    row.query = q
    row.expected_doc_ids = [...references.value]
  } else {
    row.dimension = dimension.value.trim() || '其他'
    row.turns = turns.value.map((t, i) => {
      const checks = split(t.checks),
        keywords = split(t.keywords)
      if (!error.value && !t.content.trim()) error.value = '请填写第 ' + (i + 1) + ' 轮的问题。'
      if (!error.value && i && !checks.length && !keywords.length)
        error.value = '第 ' + (i + 1) + ' 轮需要判据或关键词。'
      const original = current?.turns?.[i]
      return i
        ? {
            ...original,
            content: t.content.trim(),
            // 旧题目的 annotation 只用作无显式判据时的后备，清空时不能重新生效。
            ...(original?.annotation && !checks.length ? { annotation: undefined } : {}),
            context_checks: checks,
            expect_context_keywords: keywords,
            require_judge: t.judge,
          }
        : { ...original, content: t.content.trim() }
    })
  }
  if (!error.value && !current && total.value >= resources.value.max_cases)
    error.value = '题目数量已达到本次上传的上限。'
  if (error.value) return false
  cases.value[section.value] = current
    ? selected.value.map((c) => (c.id === id ? row : c))
    : [...selected.value, row]
  search.value = ''
  note.value = (current ? '已更新' : '已加入') + '一条草稿，保存后可评测。'
  clearForm()
  return true
}

async function readFile(event: Event) {
  const field = event.target as HTMLInputElement
  const file = field.files?.[0]
  field.value = ''
  if (!file || !resources.value || pending.value) return
  error.value = note.value = ''
  staged.value = undefined
  const ext = file.name.split('.').pop()?.toLowerCase()
  if (ext !== 'json' && ext !== 'csv') {
    error.value = '请上传 UTF-8 编码的 JSON 或 CSV 文件。'
    return
  }
  if (file.size > resources.value.max_bytes) {
    error.value = '文件超过大小限制，请拆分后再试。'
    return
  }
  pending.value = true
  try {
    staged.value = await parseDataset(file, ext)
    if (!title.value.trim()) title.value = file.name.replace(/\.[^.]+$/, '').slice(0, 60)
  } catch (cause) {
    error.value = problem(cause, '文件无法解析，请参考模板检查格式。')
  } finally {
    pending.value = false
  }
}

function appendFile() {
  if (!staged.value || !resources.value) return
  if (total.value + count(staged.value) > resources.value.max_cases) {
    error.value = '追加后题目数量超限，请分成多份题集。'
    return
  }
  const merged: EvaluationCases = {}
  for (const { key, label } of sections) {
    const items = [...(cases.value[key] ?? []), ...(staged.value[key] ?? [])]
    if (new Set(items.map((x) => x.id)).size !== items.length) {
      error.value = label + '题号与草稿重复，请修改后再导入。'
      return
    }
    if (items.length) merged[key] = items
  }
  const added = count(staged.value)
  if (!hasInput.value)
    section.value = sections.find((s) => staged.value?.[s.key]?.length)?.key ?? 'routing'
  error.value = search.value = ''
  cases.value = merged
  staged.value = undefined
  note.value = '已导入 ' + added + ' 条草稿。请核对题目和预期结果后保存。'
}

async function save() {
  if (disabled.value || staged.value) return
  if (!title.value.trim()) {
    error.value = '请填写题集名称。'
    return
  }
  if (hasInput.value && !applyEntry()) return
  if (!total.value) {
    error.value = '请先添加题目或导入文件。'
    return
  }
  pending.value = true
  try {
    const saved = await saveDataset(title.value.trim(), cases.value)
    emit('saved', saved)
  } catch (cause) {
    error.value = problem(cause, '保存失败，请检查题目格式或稍后再试。')
  } finally {
    pending.value = false
  }
}

function discardFile() {
  staged.value = undefined
  error.value = ''
}

function exportJson() {
  const blob = new Blob([JSON.stringify(cases.value, null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'MedicalMind-cases.json'
  a.click()
  URL.revokeObjectURL(a.href)
}

onMounted(async () => {
  try {
    const [info, base] = await Promise.all([
      datasetResources(),
      props.baseId ? datasetDetail(props.baseId) : undefined,
    ])
    resources.value = info
    if (base) {
      cases.value = base.cases
      title.value = base.name.slice(0, 55) + ' 副本'
      section.value = sections.find((s) => base.cases[s.key]?.length)?.key ?? 'routing'
    }
  } catch (cause) {
    error.value = problem(cause, '题目或文档目录读取失败，请关闭后重试。')
  } finally {
    pending.value = false
  }
})
</script>

<template>
  <section
    class="editor rounded-2xl border border-indigo-200 bg-white p-4 sm:p-5"
    aria-label="题集编辑器"
  >
    <div class="flex flex-wrap items-center justify-between gap-3">
      <h2 class="font-semibold">
        {{ baseId ? '编辑副本' : '新建题集'
        }}<span class="ml-2 text-sm font-normal text-slate-500">草稿 {{ total }} 条</span>
      </h2>
      <button class="plain" :disabled="pending" @click="emit('close')">关闭</button>
    </div>
    <p class="mt-2 text-xs leading-5 text-slate-500">
      请使用虚构或已脱敏的案例。保存只生成新版本，开始评测后，路由和多轮内容才会发给已配置的模型。
    </p>
    <div class="mt-4 flex flex-wrap items-end gap-3">
      <label class="min-w-0 grow basis-48"
        >题集名称<input
          v-model="title"
          placeholder="例如 门诊追问回归"
          maxlength="60"
          :disabled="disabled"
      /></label>
      <input
        ref="input"
        type="file"
        class="hidden"
        accept=".json,.csv"
        aria-label="选择题集文件"
        @change="readFile"
      />
      <button class="soft" :disabled="disabled" @click="input?.click()">上传题目</button>
      <a class="plain" :href="templateUrl('json')" download>JSON 模板</a>
      <a class="plain" :href="templateUrl('csv')" download>CSV 模板</a>
      <button class="plain" :disabled="disabled || !total || hasInput" @click="exportJson">
        导出草稿
      </button>
    </div>
    <p v-if="resources" class="mt-1 text-xs leading-5 text-slate-500">
      上传 UTF-8 文件，支持单项或混合题集。每份最多 {{ resources.max_cases }} 个用例，{{
        resources.max_bytes / 1024 / 1024
      }}
      MiB。CSV 的多值用 | 分隔。
    </p>
    <div
      v-if="staged"
      class="mt-3 flex flex-wrap items-center gap-3 rounded-xl bg-indigo-50 p-3 text-sm"
    >
      <span>已校验 {{ count(staged) }} 条</span>
      <span v-for="s in sections" :key="s.key">{{ s.label }} {{ staged[s.key]?.length ?? 0 }}</span>
      <button class="soft" :disabled="pending" @click="appendFile">加入草稿</button>
      <button class="plain" @click="discardFile">撤回文件</button>
    </div>
    <div class="mt-4 flex flex-wrap gap-2 border-b border-slate-100 pb-3">
      <button
        v-for="s in sections"
        :key="s.key"
        :disabled="disabled"
        :class="section === s.key ? 'active' : 'plain'"
        :aria-pressed="section === s.key"
        @click="section !== s.key && switchTo(s.key)"
      >
        {{ s.label }} {{ cases[s.key]?.length ?? 0 }}
      </button>
    </div>
    <div v-if="pending" class="py-3 text-sm text-slate-500" role="status">正在处理题集…</div>
    <div v-if="resources" class="mt-4 grid min-w-0 gap-5 lg:grid-cols-2">
      <fieldset class="min-w-0 space-y-3" :disabled="disabled">
        <legend class="mb-2 text-sm font-semibold">
          {{ edited ? '修改 ' + edited.id : '手动添加' }}
        </legend>
        <label v-if="section !== 'multiturn'"
          >用户问题
          <textarea
            v-model="question"
            maxlength="2000"
            rows="2"
            placeholder="输入要测试的用户问题"
          />
        </label>
        <template v-if="section === 'routing'">
          <p class="text-sm font-medium">
            预期角色<span v-if="agents.length" class="ml-2 text-xs text-indigo-600">{{
              agents.length === 1 ? '单 Agent' : '多 Agent 协作'
            }}</span>
          </p>
          <div class="flex flex-wrap gap-3">
            <label v-for="w in workers" :key="w.id" class="inline-flex! items-center gap-1">
              <input v-model="agents" type="checkbox" :value="w.id" />{{ w.label }}
            </label>
          </div>
          <p v-if="edited?.context?.recent_history?.length" class="text-xs text-slate-500">
            保留前文 · {{ edited.context.recent_history.map((m) => m.content).join(' / ') }}
          </p>
        </template>
        <template v-if="section === 'retrieval'">
          <label
            >目标文档 · 可多选
            <input v-model="docFilter" type="search" placeholder="按标题或文档 ID 筛选" />
            <select v-model="chosenDoc" aria-label="添加目标文档" @change="pickDocument">
              <option value="">
                {{ documents.length ? '选择文档加入标注' : '没有匹配的文档' }}
              </option>
              <option v-for="d in documents" :key="d.id" :value="d.id">
                {{ d.title }} · {{ d.id }}
              </option>
            </select>
          </label>
          <div class="flex flex-wrap gap-1">
            <button
              v-for="id in references"
              :key="id"
              class="soft max-w-full break-words"
              @click="references = references.filter((x) => x !== id)"
            >
              {{ titleFor(id) }} ×
            </button>
          </div>
        </template>
        <template v-if="section === 'multiturn'">
          <label
            >考察维度<input v-model="dimension" maxlength="40" placeholder="例如 状态更新"
          /></label>
          <div v-for="(t, i) in turns" :key="i" class="space-y-2 rounded-xl bg-slate-50 p-3">
            <label
              >第 {{ i + 1 }} 轮 · {{ i ? '用户追问' : '背景，不计分'
              }}<textarea v-model="t.content" rows="2" maxlength="2000" />
            </label>
            <template v-if="i">
              <label
                >判据<textarea
                  v-model="t.checks"
                  rows="2"
                  placeholder="需要正确关联的前文事实，每行一项"
                />
              </label>
              <label
                >关键词<input v-model="t.keywords" placeholder="与判据至少填一项，多词用 | 分开"
              /></label>
              <label class="flex! items-center gap-1"
                ><input v-model="t.judge" type="checkbox" />必须由模型逐项核对</label
              >
            </template>
          </div>
          <div class="flex gap-2">
            <button class="plain" :disabled="turns.length >= 12" @click="turns.push(blank())">
              增加追问
            </button>
            <button v-if="turns.length > 2" class="plain" @click="turns.pop()">移除末轮</button>
          </div>
        </template>
        <div class="flex gap-2">
          <button class="soft" @click="applyEntry">{{ edited ? '更新草稿' : '加入题集' }}</button>
          <button v-if="hasInput" class="plain" @click="clearForm">取消填写</button>
        </div>
      </fieldset>
      <div class="min-w-0 self-start rounded-xl bg-slate-50 p-3">
        <label
          >本类题目 · {{ selected.length }} 条<input
            v-model="search"
            placeholder="搜索题号或问题"
            type="search"
        /></label>
        <ul class="mt-2 max-h-80 divide-y divide-slate-200 overflow-y-auto">
          <li
            v-for="c in filtered"
            :key="c.id"
            class="flex flex-wrap items-center gap-2 py-2 text-sm"
          >
            <button
              class="min-w-0 flex-1 text-left break-words hover:text-indigo-700"
              :disabled="pending"
              @click="edit(c)"
            >
              <span class="block text-xs break-all text-slate-500"
                >{{ c.id }} ·
                {{
                  c.turns
                    ? c.turns.length + ' 轮'
                    : section === 'routing'
                      ? c.expected_agents?.length + ' 个角色'
                      : c.expected_doc_ids?.length + ' 份文档'
                }}</span
              >{{ caption(c) }}
            </button>
            <button class="text-xs text-slate-500" :disabled="pending" @click="edit(c)">
              编辑
            </button>
            <button class="text-xs text-rose-700" :disabled="pending" @click="remove(c)">
              移除
            </button>
          </li>
        </ul>
        <p v-if="!filtered.length" class="py-6 text-center text-sm text-slate-500">
          {{ selected.length ? '没有匹配项' : '可手动添加或上传文件' }}
        </p>
      </div>
    </div>
    <p v-if="error" class="mt-3 rounded-lg bg-rose-50 p-3 text-sm text-rose-700" role="alert">
      {{ error }}
    </p>
    <p v-else-if="note" class="mt-3 text-sm text-emerald-700" role="status">{{ note }}</p>
    <div
      class="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3"
    >
      <p class="text-xs text-slate-500">关闭将丢弃未保存草稿，已有题集和历史报告保持不变。</p>
      <button class="active" :disabled="disabled || !!staged" @click="save">保存并选用</button>
    </div>
  </section>
</template>

<style scoped>
.editor label {
  display: block;
  min-width: 0;
  font-size: 0.875rem;
  color: #334155;
}
.editor :is(input:not([type='file'], [type='checkbox']), textarea, select) {
  display: block;
  min-width: 0;
  width: 100%;
  max-width: 100%;
  margin-top: 0.4rem;
  border: 1px solid #cbd5e1;
  border-radius: 0.6rem;
  padding: 0.55rem 0.7rem;
  font-size: 1rem;
  line-height: 1.4;
  color: #0f172a;
  background: #fff;
}
.editor input[type='checkbox'] {
  accent-color: #4f46e5;
  width: 1rem;
  height: 1rem;
}
.editor button:enabled,
.editor a {
  cursor: pointer;
}
.editor button:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}
.active,
.soft,
.plain {
  display: inline-flex;
  justify-content: center;
  align-items: center;
  min-height: 2.45rem;
  padding: 0.5rem 0.8rem;
  border-radius: 0.65rem;
  font-size: 0.875rem;
  font-weight: 500;
}
.active {
  background: #4f46e5;
  color: white;
}
.soft {
  background: #eef2ff;
  color: #4338ca;
}
.plain {
  border: 1px solid #e2e8f0;
  color: #334155;
  background: white;
}
.editor :is(.soft, .plain):hover {
  background: #e0e7ff;
}
</style>
