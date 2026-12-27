import api from './client'

export type EvaluationKind = 'full' | 'quick' | 'replay'
export type Category = 'routing' | 'retrieval' | 'multiturn'

export interface DatasetSummary {
  id: string
  name: string
  sha256: string
  counts: Record<Category, number>
  turns: number
  checks: number
  created_at?: string
}

export interface EvaluationTurn {
  content: string
  context_checks?: string[]
  expect_context_keywords?: string[]
  require_judge?: boolean
  annotation?: string
  expect_refers_to?: string
}

export interface EvaluationCase {
  id: string
  question?: string
  expected_agents?: string[]
  expected_mode?: 'single_agent' | 'swarm'
  context?: { recent_history?: { role: 'user' | 'assistant'; content: string }[] }
  query?: string
  expected_doc_ids?: string[]
  dimension?: string
  turns?: EvaluationTurn[]
}

export type EvaluationCases = Partial<Record<Category, EvaluationCase[]>>
export interface DatasetResources {
  documents: { id: string; title: string }[]
  max_bytes: number
  max_cases: number
}

export interface EvaluationRun {
  run_id: string
  kind: EvaluationKind
  state: 'running' | 'completed' | 'partial' | 'cancelled' | 'failed'
  started_at: string
  ended_at?: string
  failed_stage?: Category | 'scoring' | 'setup'
  source_id?: string
  dataset_id?: string
  dataset_name?: string
  dataset_sha256?: string
  scores?: Partial<Record<Category, number>>
  replayable?: boolean
  progress?: {
    stage: Category | 'scoring' | 'complete'
    current?: number
    size?: number
    done?: number
    total?: number
  }
}

export interface EvaluationOverview {
  active: EvaluationRun | null
  busy: boolean
  counts: Record<Category, number>
  datasets?: DatasetSummary[]
  items: EvaluationRun[]
}

interface Metric {
  score: number
  threshold: number
  target_met?: boolean
  pass: boolean
  total_cases: number
  errors: number
  interval: [number, number] | null
}

interface RouteMetric extends Metric {
  runs: number
  correct: number
  pass_all: number
  consistency: number
  first_exact_accuracy: number
  no_majority: number
  format_retries?: Record<string, number[]>
  format_recovered?: number
  details: {
    case_id: string
    reason: string
    comparison: {
      expected_agents: string[]
      actual_agents: string[]
      expected_mode: string
      actual_mode: string
    }
    voted_result: { failed_runs: number }
  }[]
}

interface RetrievalMetric extends Metric {
  hits: number
  top_k: number
  candidate_recall: number | null
  avg_precision: number
  avg_ndcg: number
  avg_mrr: number
  channel_errors: number
  variants: Record<string, { recall: number }>
  details: { case_id: string; missing_doc_ids: string[]; losses?: Record<string, string> }[]
}

interface TurnMetric extends Metric {
  tool_text_retries?: number
  tool_text_recovered?: number
  total_checks: number
  passed_checks: number
  keyword_passes: number
  judge_calls: number
  skipped: number
  audited: number
  disagreements: number
  by_dimension: Record<string, { passed: number; total: number }>
  details: {
    case_id: string
    dimension: string
    turn_results: {
      turn_index: number
      tool_text_retries?: number
      tool_text_recovered?: number
      passed: boolean | null
      error?: string
      error_detail?: string
      judge?: { error: string }
      audit?: boolean
    }[]
  }[]
}

export interface EvaluationReport {
  run_id: string
  created_at: string
  complete: boolean
  mode: 'collect' | 'replay'
  settings: {
    limit: number | null
    model?: string
    effort?: string
    judge_model?: string
    answer_repair_sha256?: string
    dataset_id?: string
    dataset_name?: string
    dataset_sha256?: string
    duration: number
  }
  engine: { inspect_ai: string; ir_measures: string }
  results: {
    routing?: RouteMetric
    retrieval?: RetrievalMetric
    multiturn?: TurnMetric
  }
}

const actions = { headers: { 'X-MedicalMind-Evaluation': '1' } }
const endpoint = '/evaluations'

export async function evaluationOverview() {
  return (await api.get<EvaluationOverview>(endpoint)).data
}

export async function evaluationReport(run: string) {
  return (await api.get<EvaluationReport>(endpoint + '/' + encodeURIComponent(run))).data
}

export async function startEvaluation(kind: EvaluationKind, source?: string, dataset?: string) {
  return (
    await api.post<EvaluationRun>(
      endpoint,
      { kind, source_id: source, dataset_id: dataset },
      actions,
    )
  ).data
}

const library = endpoint + '/datasets'

export async function datasetResources() {
  return (await api.get<DatasetResources>(library + '/resources')).data
}

export async function datasetDetail(id: string) {
  return (
    await api.get<DatasetSummary & { cases: EvaluationCases }>(
      library + '/' + encodeURIComponent(id),
    )
  ).data
}

export async function parseDataset(file: File, format: 'json' | 'csv') {
  return (
    await api.post<EvaluationCases>(library + '/parse?format=' + format, file, {
      headers: { ...actions.headers, 'Content-Type': 'application/octet-stream' },
    })
  ).data
}

export async function saveDataset(name: string, cases: EvaluationCases) {
  return (await api.post<DatasetSummary>(library, { name, cases }, actions)).data
}

export function templateUrl(format: 'json' | 'csv') {
  return '/api' + library + '/template/' + format
}

export async function cancelEvaluation(run: string) {
  await api.post(endpoint + '/' + encodeURIComponent(run) + '/cancel', {}, actions)
}

export function downloadEvaluation(run: string, format: 'md' | 'json') {
  return '/api' + endpoint + '/' + encodeURIComponent(run) + '/download?format=' + format
}
