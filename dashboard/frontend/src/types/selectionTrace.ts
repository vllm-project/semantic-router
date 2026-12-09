/** JSON contract from pkg/selectiontrace; candidate refs retain config.ModelRef casing. */
export interface SelectionCandidateRef {
  Model: string
  LoRAName: string
  Weight: number
  UseReasoning: boolean | null
  ReasoningDescription: string
  ReasoningMode: string
  ReasoningEffort: string
}

export interface SelectionCandidateValue {
  candidate: SelectionCandidateRef
  value?: number
  metric?: string
  elimination_reason?: 'missing_measurement' | 'outside_tolerance'
}

export interface SelectionObjectiveStage {
  factor: string
  metric?: string
  percentile?: number
  action: 'applied' | 'skipped'
  reason: 'tolerance_band' | 'no_available_values' | 'incomplete_latency_coverage'
  tolerance: number
  available: number
  total: number
  candidates: SelectionCandidateValue[]
}

export type SelectionEstimateStatus = 'available' | 'unavailable' | 'deadline_exceeded'

/** One candidate's estimate; its values are present only when available. */
export interface SelectionCandidateEstimate {
  candidate: SelectionCandidateRef
  status: SelectionEstimateStatus
  reason?: string
  success_probability?: number
  calibrated: boolean
  expected_output_tokens?: number
  /** The output_length answer: each band's probability by band key. */
  output_length_probabilities?: Record<string, number>
  /** The capacity that bounded the bands, when one was known. */
  output_capacity?: number
  estimated_cost?: number
  currency?: string
  source: string
  deployment?: string
}

/** Why the objective could not choose with the estimates. */
export type SelectionEstimateFallbackReason = 'estimate_unavailable' | 'estimated_cost_unavailable'

/**
 * Per-request candidate estimates. Observe mode records them and the
 * candidate the objective would have chosen with them; apply mode chooses
 * with them unless the selection falls back.
 */
export interface SelectionCandidateEstimates {
  mode: 'observe' | 'apply'
  /** Absent in records made before apply mode existed. */
  applied?: boolean
  fallback_reason?: SelectionEstimateFallbackReason
  /** The candidate chosen without estimates. */
  base_choice?: SelectionCandidateRef
  /** The candidate chosen, or that would have been chosen, with them. */
  estimate_choice?: SelectionCandidateRef
  candidates: SelectionCandidateEstimate[]
}

/**
 * Objective evidence, before Learning or session protection. A weighted or
 * utility objective records no stages or survivors, only candidate estimates.
 */
export interface SelectionTrace {
  stages?: SelectionObjectiveStage[]
  final_survivors?: SelectionCandidateRef[]
  estimates?: SelectionCandidateEstimates
}
