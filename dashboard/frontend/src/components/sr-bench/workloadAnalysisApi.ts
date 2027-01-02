import { request } from './api'
import type { ComparisonPlan } from './workloadApi'

export interface ArmMetrics {
  completed: number
  quality_mean: number | null
  cost_per_request_usd: number | null
  p50_s: number | null
  p95_s: number | null
  latency_n: number
}

export interface WorkloadMetrics {
  cases: number
  baseline: ArmMetrics
  router: ArmMetrics
  savings_fraction: number | null
  quality: {
    scored_pairs: number
    independent_groups: number
    delta: number | null
    delta_ci95: [number, number] | null
    wins_ties_losses: Record<string, number>
  }
}

export interface WorkloadOverview {
  run_id: string
  plan: ComparisonPlan
  summary: WorkloadMetrics
  verdict: 'pass' | 'fail' | 'insufficient_evidence'
  limitations: string[]
  method: string
  criteria: { min_cases: number; quality_margin: number; min_savings: number; max_p95_s: number }
  gates: {
    quality: boolean | null
    cost: boolean | null
    latency: boolean | null
    critical_slices: Array<{ label: string; met: boolean | null }>
  }
  slices: Array<{
    label: string
    critical: boolean
    summary: WorkloadMetrics
    quality_regression: boolean
  }>
  additional_slices: number
  regressions: Array<{ event_id: string; reasons: string[]; offset: number }>
  human_review: {
    reviewed: number
    sample_size: number
    required: number
    agreement: number | null
    supported: boolean
    next_ordinal: number | null
  } | null
  spend: { known_cost_usd: number; unknown_calls: number; judge_cost_usd: number }
}

export type WorkloadDetailedReport = Pick<
  WorkloadOverview,
  'verdict' | 'limitations' | 'gates' | 'human_review'
> & {
  cases: Array<{
    event_id: string
    arms: Record<string, { final?: string; decision?: string; selected_model?: string }>
  }>
}

export interface WorkloadIteration {
  previous: { id: string; plan: ComparisonPlan; summary: WorkloadMetrics }
  current: { id: string; plan: ComparisonPlan; summary: WorkloadMetrics }
  matched_scored_pairs: number
  total_pairs: number
  quality_delta: number | null
  quality_delta_ci95: [number, number] | null
  price_changed: boolean
  quality_regressions: Array<{ event_id: string; quality_delta: number }>
  router_match_losses: string[]
  notes: string[]
}

const projectPath = (project: string) => `/workloads/projects/${encodeURIComponent(project)}`
const runPath = (project: string, run: string) =>
  `${projectPath(project)}/runs/${encodeURIComponent(run)}`
export const workloadAnalysisApi = {
  overview: (project: string, run: string, signal: AbortSignal) =>
    request<WorkloadOverview>(`${runPath(project, run)}/overview`, { signal }),
  report: (project: string, run: string, signal: AbortSignal) =>
    request<WorkloadDetailedReport>(`${runPath(project, run)}/report`, { signal }),
  iterations: (project: string, previous: string, current: string, signal: AbortSignal) =>
    request<WorkloadIteration>(
      `${projectPath(project)}/iterations?${new URLSearchParams({ previous, current })}`,
      { signal },
    ),
  review: (project: string, run: string, ordinal: number, signal: AbortSignal) =>
    request<{ messages: unknown; answer_a: string; answer_b: string }>(
      `${runPath(project, run)}/review/${ordinal}`,
      { signal },
    ),
  vote: (project: string, run: string, ordinal: number, preference: 'A' | 'B' | 'tie') =>
    request<{ saved: boolean }>(`${runPath(project, run)}/review/${ordinal}`, {
      method: 'POST',
      body: JSON.stringify({ preference }),
    }),
}
