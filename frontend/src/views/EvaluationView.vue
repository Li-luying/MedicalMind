<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import DatasetEditor from '../components/evaluation/DatasetEditor.vue'
import {
  cancelEvaluation,
  downloadEvaluation,
  evaluationOverview,
  evaluationReport,
  startEvaluation,
  type Category,
  type DatasetSummary,
  type EvaluationKind,
  type EvaluationOverview,
  type EvaluationReport,
  type EvaluationRun,
} from '../api/evaluations'

const overview = ref<EvaluationOverview>()
const datasetId = ref('builtin')
const editor = ref<'new' | 'copy'>()
const dataset = computed(() => overview.value?.datasets?.find((d) => d.id === datasetId.value))
const counts = computed(() => dataset.value?.counts ?? overview.value?.counts)
const total = computed(() => Object.values(counts.value ?? {}).reduce((n, v) => n + v, 0))
const report = ref<EvaluationReport>()
const loading = ref(true)
const pending = ref(false)
const error = ref('')
const selected = ref('')
const reportPanel = ref<HTMLElement>()
const stage = ref<Category>('routing')
const stages = {
  setup: '环境准备',
  routing: '路由',
  retrieval: '检索',
  multiturn: '多轮对话',
  scoring: '离线评分',
  complete: '生成报告',
}
const kinds = { full: '全量评测', quick: '快速验证', replay: '离线复算' }
const states = {
  running: '运行中',
  completed: '完成',
  partial: '执行有异常',
  failed: '未完成',
  cancelled: '已取消',
}
const reason: Record<string, string> = {
  no_majority: '没有过半票',
  mode: '模式错误',
  missing_agent: '漏选',
  extra_agent: '多选',
  wrong_agent: 'Agent 不匹配',
  gate: '相关度过滤',
  candidate: '未进候选池',
  ranking: '排序截断',
  unresolved: '排名未复现',
  missing_fact: '遗漏前文',
  wrong_subject: '混淆主体',
  stale_state: '未更新状态',
  irrelevant: '未回应追问',
  contradiction: '前后矛盾',
  judge_error: '评审失败',
  generation_error: '生成失败',
}
const variants: Record<string, string> = {
  dense: '向量',
  bm25: 'BM25',
  rrf: '等权 RRF',
  weighted: '融合 + 实体',
  document_first: '先去重再过滤',
  chunk_first: '先过滤再去重',
}
const time = (v: string) =>
  new Date(v).toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
const pct = (v?: number | null) => (v == null ? '—' : (v * 100).toFixed(1) + '%')
// 例如 89.99% 不能在未达标的卡片上被四舍五入为 90.0%。
const displayScore = (score: number, target: number) =>
  score < target && pct(score) === pct(target) ? '<' + pct(target) : pct(score)
const busy = computed(
  () => pending.value || loading.value || !!overview.value?.busy || !!editor.value,
)
const active = computed(() => overview.value?.active)
const progress = computed(() => active.value?.progress)
const current = computed(() => overview.value?.items.find((r) => r.run_id === report.value?.run_id))
const executionIssues = computed(() => {
  const { routing, retrieval, multiturn } = report.value?.results ?? {}
  const issues: string[] = []
  if (routing?.errors) issues.push(`路由有 ${routing.errors} 票执行异常。`)
  if (retrieval?.errors) issues.push(`知识库检索失败 ${retrieval.errors} 次。`)
  if (retrieval?.channel_errors) issues.push(`检索候选采集失败 ${retrieval.channel_errors} 次。`)
  if (multiturn?.errors) {
    const item = multiturn.details.find((d) => d.turn_results.some((t) => t.error))
    const turn = item?.turn_results.find((t) => t.error)
    let message = `多轮对话有 ${multiturn.errors} 轮执行异常。`
    if (item && turn?.error) {
      const why = turn.error_detail || reason[turn.error] || '执行失败'
      message += `${item.case_id} 第 ${turn.turn_index + 1} 轮${why}`
      message += turn.passed === false ? '，已按未通过计分。' : '。'
    }
    issues.push(message)
  }
  return issues
})
const cards = computed(() => {
  const { routing: r, retrieval: k, multiturn: m } = report.value?.results ?? {}
  const rows: {
    key: Category
    title: string
    caption: string
    value: number
    target: number
    met: boolean
    ci: string
  }[] = []
  if (r)
    rows.push({
      key: 'routing',
      title: '路由精确匹配率',
      caption: r.correct + ' / ' + r.total_cases + ' 题 · 每题 ' + r.runs + ' 票',
      value: r.score,
      target: r.threshold,
      met: r.target_met ?? r.score >= r.threshold,
      ci: r.interval?.map(pct).join(' – ') ?? '',
    })
  if (k)
    rows.push({
      key: 'retrieval',
      title: '知识库 Recall@' + k.top_k,
      caption: k.total_cases + ' 题 · ' + k.hits + ' 题命中',
      value: k.score,
      target: k.threshold,
      met: k.target_met ?? k.score >= k.threshold,
      ci: k.interval?.map(pct).join(' – ') ?? '',
    })
  if (m)
    rows.push({
      key: 'multiturn',
      title: '多轮上下文准确率',
      caption: m.passed_checks + ' / ' + m.total_checks + ' 个追问 · ' + m.total_cases + ' 组',
      value: m.score,
      target: m.threshold,
      met: m.target_met ?? m.score >= m.threshold,
      ci: m.interval?.map(pct).join(' – ') ?? '',
    })
  return rows
})
const breakdown = computed(() => {
  const { routing: r, retrieval: k, multiturn: m } = report.value?.results ?? {}
  if (stage.value === 'routing' && r)
    return [
      ['首轮准确率', pct(r.first_exact_accuracy)],
      ['全部正确 Pass^' + r.runs, pct(r.pass_all)],
      ['完全一致率', pct(r.consistency)],
      ['无多数票', r.no_majority + ' 题'],
      ['执行异常', r.errors + ' 次'],
    ]
  if (stage.value === 'retrieval' && k)
    return [
      ['候选召回率', pct(k.candidate_recall)],
      ['Precision@' + k.top_k, pct(k.avg_precision)],
      ['MRR', k.avg_mrr.toFixed(3)],
      ['nDCG', k.avg_ndcg.toFixed(3)],
      ['采集异常', k.errors + k.channel_errors + ' 次'],
    ]
  if (m)
    return [
      ['规则通过', m.keyword_passes + ' 轮'],
      ['评审请求', m.judge_calls + ' 次'],
      ['抽检分歧', m.disagreements + ' / ' + m.audited],
      ['不计分', m.skipped + ' 轮'],
      ['执行异常', m.errors + ' 次'],
    ]
  return []
})
const subgroups = computed(() => {
  const { retrieval: k, multiturn: m } = report.value?.results ?? {}
  if (stage.value === 'retrieval' && k)
    return Object.entries(k.variants).map(([label, v]) => [variants[label] ?? label, pct(v.recall)])
  if (stage.value === 'multiturn' && m)
    return Object.entries(m.by_dimension).map(([label, v]) => [label, v.passed + ' / ' + v.total])
  return []
})
const retries = computed(() => {
  const { routing, multiturn } = report.value?.results ?? {}
  if (stage.value === 'routing' && routing?.format_retries) {
    const entries = Object.entries(routing.format_retries)
    const count = entries.reduce((n, [, attempts]) => n + attempts.length, 0)
    return {
      title:
        '路由格式重试 ' + count + ' 次，恢复有效输出 ' + (routing.format_recovered ?? 0) + ' 次',
      note: '每票最多重试一次。只按最终分工计一票，格式修复后仍可能分错。',
      rows: entries.map(([key, attempts]) => key + ' · 第 ' + attempts.join('、') + ' 票'),
    }
  }
  if (stage.value === 'multiturn' && multiturn?.tool_text_retries)
    return {
      title:
        '拦截工具文本后重答 ' +
        multiturn.tool_text_retries +
        ' 次，恢复正文 ' +
        (multiturn.tool_text_recovered ?? 0) +
        ' 次',
      note: '重答次数包含首轮。评分时每个追问只算一次。',
      rows: multiturn.details.flatMap((item) =>
        item.turn_results
          .filter((turn) => turn.tool_text_retries)
          .map(
            (turn) =>
              item.case_id +
              ' · 第 ' +
              (turn.turn_index + 1) +
              ' 轮 · 恢复 ' +
              (turn.tool_text_recovered ?? 0) +
              ' / ' +
              turn.tool_text_retries,
          ),
      ),
    }
  return null
})
const misses = computed(() => {
  const { routing: r, retrieval: k, multiturn: m } = report.value?.results ?? {}
  if (stage.value === 'routing' && r)
    return r.details
      .filter((d) => d.reason !== 'ok' || d.voted_result.failed_runs)
      .map((d) => {
        const c = d.comparison
        return [
          d.case_id,
          [
            reason[d.reason],
            d.voted_result.failed_runs ? d.voted_result.failed_runs + ' 票异常' : '',
          ]
            .filter(Boolean)
            .join(' · '),
          '预期 ' +
            c.expected_mode +
            ' · ' +
            c.expected_agents.join(' + ') +
            '，实际 ' +
            c.actual_mode +
            ' · ' +
            (c.actual_agents.join(' + ') || '无'),
        ]
      })
  if (stage.value === 'retrieval' && k)
    return k.details.flatMap((d) =>
      d.missing_doc_ids.map((doc) => [d.case_id, reason[d.losses?.[doc] ?? ''] ?? '采集异常', doc]),
    )
  if (m)
    return m.details.flatMap((d) =>
      d.turn_results
        .filter((t) => t.error || t.passed === false || (t.audit && t.judge?.error !== 'none'))
        .map((t) => [
          d.case_id + ' · 第 ' + (t.turn_index + 1) + ' 轮',
          reason[t.error || t.judge?.error || ''] ?? '需复核',
          [d.dimension, t.error_detail, t.audit ? '规则抽检' : ''].filter(Boolean).join(' · '),
        ]),
    )
  return []
})

let timer: ReturnType<typeof setTimeout> | undefined
let stopped = false
let generation = 0
let requested = ''
async function selectRun(row: EvaluationRun, scroll = false) {
  if (!row.scores) return
  const id = row.run_id
  selected.value = id
  error.value = ''
  try {
    const data = await evaluationReport(id)
    if (stopped || selected.value !== id) return
    report.value = data
    stage.value = cards.value[0]?.key ?? 'routing'
    if (scroll) {
      await nextTick()
      reportPanel.value?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
    }
  } catch {
    if (selected.value === id) {
      selected.value = report.value?.run_id ?? ''
      error.value = '报告暂时无法读取，请稍后再试。'
    }
  }
}

async function refresh() {
  clearTimeout(timer)
  const stamp = ++generation
  let poll = false
  try {
    const data = await evaluationOverview()
    if (stopped || stamp !== generation) return
    overview.value = data
    poll = data.busy
    if (data.active) requested = data.active.run_id
    const finished = data.items.find((r) => r.run_id === requested && r.state !== 'running')
    if (finished) requested = ''
    if (finished?.scores) await selectRun(finished)
    else if (!selected.value) {
      const latest =
        data.items.find((r) => r.kind === 'full' && r.scores) ?? data.items.find((r) => r.scores)
      if (latest) await selectRun(latest)
    }
    if (finished?.state === 'failed')
      error.value =
        '任务在' +
        stages[finished.failed_stage ?? 'setup'] +
        '阶段停止，请检查模型、索引或评测依赖。'
    if (error.value === '任务状态暂不可用，正在重试。') error.value = ''
  } catch {
    if (stamp === generation) {
      error.value = '任务状态暂不可用，正在重试。'
      poll = true
    }
  } finally {
    if (stamp === generation) {
      loading.value = false
      if (poll && !stopped) timer = setTimeout(refresh, 3000)
    }
  }
}

function retry() {
  error.value = ''
  void refresh()
}

async function selectSaved(saved: DatasetSummary) {
  if (overview.value) overview.value.datasets = [...(overview.value.datasets ?? []), saved]
  datasetId.value = saved.id
  editor.value = undefined
  await refresh()
}

async function submit(kind: EvaluationKind) {
  if (busy.value) return
  pending.value = true
  error.value = ''
  try {
    const job = await startEvaluation(
      kind,
      kind === 'replay' ? report.value?.run_id : undefined,
      kind === 'replay' || datasetId.value === 'builtin' ? undefined : datasetId.value,
    )
    requested = job.run_id
  } catch {
    error.value = '未能启动任务，请检查服务状态或等待当前任务结束。'
  } finally {
    await refresh()
    pending.value = false
  }
}

async function stopJob() {
  if (!active.value || pending.value) return
  pending.value = true
  try {
    await cancelEvaluation(active.value.run_id)
  } catch {
    error.value = '未能取消任务，已重新读取状态。'
  } finally {
    await refresh()
    pending.value = false
  }
}

onMounted(refresh)
onUnmounted(() => {
  stopped = true
  clearTimeout(timer)
})
</script>

<template>
  <div class="h-full overflow-y-auto bg-slate-50 px-4 py-5 text-slate-800 sm:p-6">
    <div class="mx-auto max-w-6xl space-y-5">
      <section class="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 class="text-xl font-semibold tracking-tight text-slate-950">Agent 评测中心</h1>
          <p class="mt-1.5 text-sm leading-6 text-slate-500">
            <template v-if="counts"
              >共 {{ total }} 个用例 · {{ counts.routing }} 道路由题 ·
              {{ counts.retrieval }} 道检索题 · {{ counts.multiturn }} 组多轮对话</template
            >
          </p>
        </div>
        <div class="flex flex-wrap gap-2">
          <button class="secondary" :disabled="busy || !overview" @click="submit('quick')">
            快速验证
          </button>
          <button class="primary" :disabled="busy || !overview" @click="submit('full')">
            <svg viewBox="0 0 20 20" class="size-4 fill-current" aria-hidden="true">
              <path d="M5 3a1 1 0 0 1 1.5-.86l11 7a1 1 0 0 1 0 1.72l-11 7A1 1 0 0 1 5 17z" />
            </svg>
            {{ overview?.busy ? '评测运行中' : '开始评测' }}
          </button>
        </div>
      </section>
      <section class="panel space-y-2 p-4" v-if="overview?.datasets?.length">
        <div class="flex flex-wrap items-center gap-2">
          <label for="evaluation-dataset" class="text-sm font-medium">评测题集</label>
          <select
            id="evaluation-dataset"
            v-model="datasetId"
            :disabled="busy"
            class="min-h-10 min-w-0 max-w-full grow basis-48 rounded-lg border border-slate-200 px-3 text-base sm:text-sm"
          >
            <option v-for="item in overview.datasets" :key="item.id" :value="item.id">
              {{ item.name }} · {{ item.sha256.slice(0, 8)
              }}{{ item.created_at ? ' · ' + time(item.created_at) : '' }}
            </option>
          </select>
          <button class="secondary" :disabled="busy" @click="editor = 'copy'">
            查看和编辑副本
          </button>
          <button class="secondary text-indigo-700!" :disabled="busy" @click="editor = 'new'">
            新建题集 / 上传
          </button>
        </div>
        <p class="text-xs leading-5 text-slate-500">
          <span v-if="dataset?.turns"
            >对话共 {{ dataset.turns }} 轮，{{ dataset.checks }} 个追问计分。</span
          >
          开始评测会运行所选题集，快速验证仅跑每项首例。路由和对话消耗模型额度，纯检索和离线复算不调用模型。
        </p>
      </section>
      <DatasetEditor
        v-if="editor"
        :base-id="editor === 'copy' ? datasetId : undefined"
        @close="editor = undefined"
        @saved="selectSaved"
      />
      <div
        v-if="error"
        role="alert"
        class="flex items-center justify-between gap-3 rounded-xl bg-rose-50 p-4 text-sm text-rose-800"
      >
        <span>{{ error }}</span>
        <button class="shrink-0 underline" @click="retry">刷新</button>
      </div>
      <div v-if="loading" role="status" class="panel p-6 text-sm text-slate-500">
        正在读取评测记录…
      </div>
      <section v-if="active" role="status" class="panel p-4 sm:p-5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <p class="text-sm font-semibold text-indigo-700">
              {{ kinds[active.kind] }} · {{ active.dataset_name ?? '内置基准' }} ·
              {{ progress ? stages[progress.stage] : '准备环境'
              }}<span v-if="progress?.size" class="ml-2 tabular-nums"
                >{{ progress.current }} / {{ progress.size }}</span
              >
            </p>
            <p class="mt-1 text-xs text-slate-500">任务在后台执行，离开本页后仍可回来查看。</p>
          </div>
          <button class="secondary" :disabled="pending" @click="stopJob">取消任务</button>
        </div>
        <progress
          class="mt-4 block h-2 w-full"
          aria-label="已完成的题目和会话"
          :value="progress?.done"
          :max="progress?.total ?? 1"
        />
      </section>
      <section v-if="report" ref="reportPanel" class="space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="font-semibold">
              {{ report.settings.limit ? '快速验证报告' : '评测报告'
              }}<span
                v-if="report.mode === 'replay'"
                class="ml-2 text-sm font-normal text-indigo-600"
                >复算</span
              >
            </h2>
            <p class="mt-1 break-all text-xs leading-5 text-slate-500">
              {{ current?.dataset_name ?? report.settings.dataset_name ?? '内置基准' }}
              <span v-if="current?.dataset_sha256 || report.settings.dataset_sha256">
                ·
                {{ (current?.dataset_sha256 ?? report.settings.dataset_sha256)?.slice(0, 8) }}</span
              >
              · {{ time(report.created_at) }} · {{ report.settings.model || '本地检索' }}
              {{ report.settings.effort || '' }} · 原始采集耗时 {{ report.settings.duration }} 秒
            </p>
          </div>
          <div class="flex flex-wrap gap-2">
            <button
              v-if="current?.replayable"
              class="secondary"
              :disabled="busy"
              @click="submit('replay')"
            >
              离线复算
            </button>
            <a class="secondary" :href="downloadEvaluation(report.run_id, 'md')" download
              >下载报告</a
            >
            <a class="secondary" :href="downloadEvaluation(report.run_id, 'json')" download>JSON</a>
          </div>
        </div>
        <p
          v-if="(current?.dataset_id ?? report.settings.dataset_id ?? 'builtin') !== datasetId"
          class="rounded-lg bg-indigo-50 px-3 py-2 text-xs text-indigo-800"
        >
          这里展示的是其他题集的历史报告。点击开始评测运行上方选中的题集，离线复算沿用此报告的原题集。
        </p>
        <p
          v-if="!report.complete"
          class="rounded-lg bg-amber-50 px-3 py-2 text-xs leading-5 text-amber-900"
        >
          {{ executionIssues.join(' ') || '本次执行有异常，已保留记录。' }}
        </p>
        <div
          class="grid gap-3"
          :class="
            cards.length === 3 ? 'md:grid-cols-3' : cards.length === 2 ? 'md:grid-cols-2' : ''
          "
        >
          <button
            v-for="card in cards"
            :key="card.key"
            class="panel cursor-pointer p-4 text-left transition hover:border-indigo-400 sm:p-5"
            :class="{ chosen: stage === card.key }"
            :aria-pressed="stage === card.key"
            @click="stage = card.key"
          >
            <span
              class="flex flex-wrap items-center justify-between gap-1 text-sm font-medium text-slate-600"
            >
              {{ card.title }}
              <span
                class="rounded-full px-2 py-0.5 text-xs"
                :class="card.met ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-800'"
                >{{ card.met ? '达到目标' : '低于目标' }}</span
              >
            </span>
            <span class="mt-2 flex items-baseline gap-2">
              <strong class="text-3xl font-semibold tracking-tight tabular-nums text-slate-950">{{
                displayScore(card.value, card.target)
              }}</strong>
              <span class="text-xs text-slate-500">目标 ≥{{ pct(card.target) }}</span>
            </span>
            <span class="relative my-3 block h-1.5 rounded-full bg-slate-100" aria-hidden="true">
              <span
                class="block h-full rounded-full bg-indigo-500"
                :style="{ width: pct(card.value) }"
              />
              <span
                class="absolute -top-1 h-3.5 w-0.5 bg-slate-700"
                :style="{ left: pct(card.target) }"
              />
            </span>
            <span class="block text-xs leading-5 text-slate-600">{{ card.caption }}</span>
            <span v-if="card.ci" class="text-xs text-slate-500">95% 区间 {{ card.ci }}</span>
          </button>
        </div>
        <div class="panel space-y-4 p-4 sm:p-5">
          <h3 class="font-semibold">{{ stages[stage] }}诊断</h3>
          <dl class="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
            <div v-for="[name, val] in breakdown" :key="name">
              <dt class="text-xs text-slate-500">{{ name }}</dt>
              <dd class="mt-1 text-base font-semibold tabular-nums">{{ val }}</dd>
            </div>
          </dl>
          <div
            v-if="subgroups.length"
            class="flex flex-wrap gap-2 rounded-lg bg-slate-50 p-3 text-xs leading-5 text-slate-600"
          >
            <span class="font-semibold">{{
              stage === 'retrieval' ? '消融召回率' : '各维度通过数'
            }}</span>
            <span v-for="[name, val] in subgroups" :key="name" class="mr-2"
              >{{ name }} {{ val }}</span
            >
          </div>
          <details
            v-if="retries"
            class="rounded-lg bg-indigo-50 px-3 py-2 text-xs leading-5 text-indigo-900"
          >
            <summary class="cursor-pointer font-medium">{{ retries.title }}</summary>
            <p class="my-1">{{ retries.note }}</p>
            <ul class="max-h-40 overflow-auto">
              <li v-for="line in retries.rows" :key="line" class="break-all">{{ line }}</li>
            </ul>
          </details>
          <details v-if="misses.length" class="border-t border-slate-100 pt-3" open>
            <summary class="cursor-pointer text-sm text-slate-600">
              待复核记录（{{ misses.length }}）
            </summary>
            <div class="mt-2 max-h-72 divide-y divide-slate-100 overflow-y-auto">
              <div
                v-for="([id, why, detail], idx) in misses"
                :key="idx"
                class="grid gap-1 py-2 text-xs leading-5 sm:grid-cols-[9rem_9rem_1fr]"
              >
                <span class="font-mono text-slate-500">{{ id }}</span
                ><span class="font-medium text-amber-800">{{ why }}</span
                ><span class="break-all text-slate-600">{{ detail }}</span>
              </div>
            </div>
          </details>
          <p v-else class="text-sm text-emerald-700">本项暂无失败记录</p>
          <p v-if="stage === 'multiturn'" class="text-xs leading-5 text-slate-600">
            仅检查追问与前文的关联，不评价临床正确性。
            <template v-if="!report.settings.answer_repair_sha256">
              此次采集早于工具文本校验，首轮输出格式未单独检查。
            </template>
            <template v-if="report.settings.judge_model === report.settings.model">
              回答和评审使用同一模型，结果可能偏高。
            </template>
          </p>
          <p class="text-xs leading-5 text-slate-500">
            Inspect AI {{ report.engine.inspect_ai }} · ir_measures
            {{ report.engine.ir_measures }} ·
            自动评测仅反映本题集表现。评分方法和论文依据见下载报告。
          </p>
        </div>
      </section>
      <section
        v-else-if="!loading && !active && !error"
        class="panel p-8 text-center text-sm text-slate-500"
      >
        暂无评测报告。可先快速验证三项流程，再运行完整题集。
      </section>
      <section v-if="overview?.items.length" class="panel">
        <div class="flex items-center justify-between gap-3 px-4 py-4 sm:px-5">
          <h2 class="font-semibold">评测历史</h2>
          <button class="text-sm font-medium text-indigo-600" @click="refresh">刷新记录</button>
        </div>
        <div class="divide-y divide-slate-100 border-t border-slate-100">
          <button
            v-for="row in overview.items"
            :key="row.run_id"
            class="flex w-full flex-wrap items-center gap-x-4 gap-y-1 rounded-lg px-4 py-3 text-left text-sm enabled:cursor-pointer enabled:hover:bg-indigo-50 sm:px-5"
            :class="{ 'bg-indigo-50/70': row.run_id === selected }"
            :disabled="!row.scores"
            @click="selectRun(row, true)"
          >
            <span class="font-medium">{{ kinds[row.kind] }}</span>
            <span v-if="row.dataset_name" class="max-w-full break-all text-xs text-slate-600"
              >{{ row.dataset_name }} · {{ row.dataset_sha256?.slice(0, 8) }}</span
            >
            <span class="text-xs text-slate-500">{{ time(row.started_at) }}</span>
            <span class="text-xs text-slate-500">{{ states[row.state] }}</span>
            <span v-if="row.failed_stage" class="text-xs text-amber-800">
              {{ stages[row.failed_stage] }}阶段
            </span>
            <span
              v-if="row.scores"
              class="ml-auto flex flex-wrap gap-3 text-xs tabular-nums text-slate-600"
            >
              <span v-for="(value, key) in row.scores" :key="key"
                >{{ stages[key] }} {{ pct(value) }}</span
              >
              <span class="text-indigo-600">{{
                row.run_id === selected ? '当前报告' : '查看'
              }}</span>
            </span>
          </button>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.panel {
  background: white;
  border: 1px solid #e2e8f0;
  border-radius: 1rem;
  box-shadow: 0 2px 5px #0f172a04;
}
.chosen {
  border-color: #6366f1;
  box-shadow: 0 0 0 1px #6366f1;
}
.primary,
.secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  min-height: 2.5rem;
  padding: 0.5rem 0.9rem;
  border-radius: 0.65rem;
  font-weight: 500;
  font-size: 0.875rem;
  cursor: pointer;
  transition: background 0.15s;
}
.primary {
  background: #4f46e5;
  color: white;
}
.primary:hover {
  background: #4338ca;
}
.secondary {
  background: white;
  color: #334155;
  border: 1px solid #e2e8f0;
}
.secondary:hover {
  background: #f8fafc;
}
.secondary:disabled,
.primary:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
progress {
  accent-color: #4f46e5;
}
</style>
