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

const projectPath = (project: string) => `/workloads/projects/${encodeURIComponent(project)}`
const post = <T>(path: string, body: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: 'POST', body: JSON.stringify(body), signal })

export const workloadDatasetApi = {
  preview: (project: string, jsonl: string, signal: AbortSignal) =>
    post<UploadPreview>(`${projectPath(project)}/imports/preview`, { jsonl }, signal),
}

export const workloadProjectApi = {
  retention: (project: string, days: number | null) =>
    post<Project>(`${projectPath(project)}/retention`, { days }),
  rotate: (project: string) =>
    post<Project & { ingest_token: string }>(`${projectPath(project)}/rotate-token`, {}),
  remove: (project: string, name: string) =>
    post<{ deleted: boolean }>(`${projectPath(project)}/delete`, { name }),
}
