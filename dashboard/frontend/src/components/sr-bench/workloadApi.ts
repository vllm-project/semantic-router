import { request } from './api'

export interface Project {
  id: string
  name: string
  retention_days?: number | null
}

export interface CaptureStatus {
  enabled: boolean
  comparison_enabled: boolean
  capture_origin: string
  storage_issue?: { code: string; error: string; retryable: boolean } | null
}

export interface Trace {
  seq: number
  event_id: string
  received_at: string
  replayable: boolean
  reasons: string[]
  payload: {
    model: string
    status: string
    duration_ms?: number
    capture_content: boolean
    request?: unknown
    response?: unknown
  }
}

export const workloadApi = {
  status: (signal: AbortSignal) => request<CaptureStatus>('/workloads/status', { signal }),
  projects: (signal: AbortSignal) =>
    request<{ projects: Project[] }>('/workloads/projects', { signal }),
  create: (name: string) =>
    request<Project & { ingest_token: string }>('/workloads/projects', {
      method: 'POST',
      body: JSON.stringify({ name }),
    }),
  traces: (
    project: string,
    signal: AbortSignal,
    before: number | undefined,
    search: string,
    replayable: boolean,
  ) =>
    request<{ traces: Trace[]; next_cursor: number | null }>(
      `/workloads/projects/${encodeURIComponent(project)}/traces?limit=20${before ? `&before=${before}` : ''}&q=${encodeURIComponent(search)}&replayable=${replayable ? 1 : 0}`,
      { signal },
    ),
}

export interface UploadRow {
  line: number
  event_id?: string
  model?: string
  status: 'replayable' | 'duplicate' | 'rejected' | 'not_replayable'
  reasons: string[]
}

export interface UploadPreview {
  preview_sha256: string
  counts: Record<UploadRow['status'], number>
  rows: UploadRow[]
}

export interface WorkloadDataset {
  id: string
  name: string
  sha256: string
  case_count: number
  created_at: string
}

export interface DatasetSelection {
  name: string
  event_ids: string[]
  upload?: string
  upload_ids?: string[]
  preview_sha256?: string
  split: boolean
  references: Record<string, string>
}

export interface DatasetPage extends WorkloadDataset {
  next_offset: number | null
  split_counts?: { dev: number; holdout: number }
  curation: {
    sources: { captured_count: number; uploaded_count: number }
    references: Record<string, string>
    membership: Record<string, 'dev' | 'holdout'>
  } | null
  cases: Array<{ event_id: string; model: string; request: unknown }>
}

const projectPath = (project: string) => `/workloads/projects/${encodeURIComponent(project)}`
const post = <T>(path: string, body: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: 'POST', body: JSON.stringify(body), signal })

export const workloadDatasetApi = {
  preview: (project: string, jsonl: string, signal: AbortSignal) =>
    post<UploadPreview>(`${projectPath(project)}/imports/preview`, { jsonl }, signal),
  save: (project: string, selection: DatasetSelection) =>
    post<WorkloadDataset>(`${projectPath(project)}/datasets`, selection),
  list: (project: string, signal: AbortSignal) =>
    request<{ datasets: WorkloadDataset[] }>(`${projectPath(project)}/datasets`, { signal }),
  get: (project: string, dataset: string, offset: number, signal: AbortSignal) =>
    request<DatasetPage>(
      `${projectPath(project)}/datasets/${encodeURIComponent(dataset)}?offset=${offset}`,
      { signal },
    ),
}

export interface WorkloadTarget {
  id: string
  kind: 'single' | 'mom'
  model: string
  config_hash: string | null
  priced: boolean
}

export interface ComparisonConfig {
  name: string
  dataset_id: string
  baseline: string
  router: string
  scorer: 'diagnostic' | 'exact_match' | 'pairwise_judge'
  split: 'all' | 'dev' | 'holdout'
  judge?: string
  critical_slices?: string[]
  thresholds?: { min_cases: number; quality_margin: number; min_savings: number; max_p95_s: number }
  limits: { max_output_tokens: number; max_run_seconds: number; max_cost_usd: number | null }
}

export interface ComparisonPlan {
  name: string
  dataset_id: string
  dataset_sha256: string
  thresholds?: ComparisonConfig['thresholds']
  critical_slices?: string[]
  sha256: string
  scorer: ComparisonConfig['scorer']
  split: ComparisonConfig['split']
  limits: ComparisonConfig['limits']
  targets: { baseline: WorkloadTarget; router: WorkloadTarget; judge?: WorkloadTarget }
}

export interface ComparisonReview {
  id?: string
  plan: ComparisonPlan
  preflight: {
    ready: boolean
    subject_reservations_usd?: number | null
    case_count: number
    model_calls_per_attempt: number
    targets: Array<{ role: string; reachable: boolean }>
    notice: string
  }
}

export interface WorkloadRun {
  id: string
  name: string
  status: string
  total: number
  finished: number
}

export interface ComparisonArm {
  status: string
  final: string | null
  model: string | null
  selected_model: string | null
  decision: string | null
  latency_s: number | null
  ttft_s: number | null
  cost_usd: number | null
  usage: Record<string, number> | null
  error: string | null
}

export interface ComparisonPage extends Omit<WorkloadRun, 'name'> {
  plan: ComparisonPlan
  stop_reason: string | null
  spend: { known_cost_usd: number; unknown_calls: number; calls: number }
  next_offset: number | null
  cases: Array<{
    event_id: string
    messages: unknown
    status: string
    error: string | null
    quality: { baseline?: number; router?: number; reference?: string } | null
    arms: { baseline?: ComparisonArm; router?: ComparisonArm }
  }>
}

export const workloadComparisonApi = {
  targets: (signal: AbortSignal) =>
    request<{ targets: WorkloadTarget[] }>('/workloads/targets', { signal }),
  review: (project: string, config: ComparisonConfig) =>
    post<ComparisonReview>(`${projectPath(project)}/plans`, config),
  start: (project: string, planId: string, key: string) =>
    post<{ id: string }>(`${projectPath(project)}/runs`, { plan_id: planId, request_key: key }),
  list: (project: string, signal: AbortSignal) =>
    request<{ runs: WorkloadRun[] }>(`${projectPath(project)}/runs`, { signal }),
  get: (project: string, id: string, offset: number, signal: AbortSignal) =>
    request<ComparisonPage>(
      `${projectPath(project)}/runs/${encodeURIComponent(id)}?offset=${offset}`,
      { signal },
    ),
  report: (project: string, id: string) =>
    request<unknown>(`${projectPath(project)}/runs/${encodeURIComponent(id)}/report`),
  cancel: (project: string, id: string) =>
    post<{ cancel_requested: boolean }>(
      `${projectPath(project)}/runs/${encodeURIComponent(id)}/cancel`,
      {},
    ),
}

export const workloadProjectApi = {
  retention: (project: string, days: number | null) =>
    post<Project>(`${projectPath(project)}/retention`, { days }),
  rotate: (project: string) =>
    post<Project & { ingest_token: string }>(`${projectPath(project)}/rotate-token`, {}),
  remove: (project: string, name: string) =>
    post<{ deleted: boolean }>(`${projectPath(project)}/delete`, { name }),
}
