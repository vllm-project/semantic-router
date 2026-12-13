// The parts of a Replay record the session replay reads, as the Router writes
// them (routerreplay/store, sessionpolicy, extproc/session_failover.go and the
// fallback audit). Every field is a label, an id or a number: the replay never
// reads prompts, bodies, tool payloads or the harness's session name.

import type { InsightsRecord } from './insightsPageTypes'

/** One action's utility in USD, as sessionpolicy.Terms records it. */
export interface ReplayUtilityTerms {
  p?: number
  quality: number
  tokens: number
  cache: number
  latency: number
  friction: number
  hysteresis: number
  u: number
}

/** A (model, effort) step of a decision's ladder. */
export interface ReplayPolicyStep {
  model: string
  effort?: string
  rung?: number
}

/** What the session policy read from the conversation and the memory. */
export interface ReplayPolicyEvidence {
  negatives?: number
  negative?: number
  tool_results?: number
  tool_failures?: number
  test?: string
  interrupt?: boolean
  retry?: boolean
  gap_odds?: number
  continuing?: number
  p_warm?: number
  prefix_tokens?: number
}

/** The fresh gate on a new task's first step (sessionpolicy.GateTrace). */
export interface ReplayFreshGate {
  mode: string
  calibration_id?: string
  code: boolean
  type_source: string
  harness?: string
  p_code: number
  score: number
  threshold: number
  pass: boolean
  model?: string
  applied?: boolean
  reason?: string
}

/** The session policy's decision for an instruction (sessionpolicy.Trace), under session_policy.utility. */
export interface ReplayPolicyTrace {
  version?: number
  mode?: string
  calibration_id?: string
  value_usd?: number
  instr?: number
  segment?: number
  opener_resolved?: boolean
  complexity?: string
  pace?: string
  held?: ReplayPolicyStep
  evidence?: ReplayPolicyEvidence
  actions?: Record<string, ReplayUtilityTerms>
  steps?: Record<string, ReplayPolicyStep>
  chosen?: string
  runner_up?: string
  margin?: number
  rule?: string
  continuity?: Record<string, number>
  feedback?: Record<string, number>
  task_type?: Record<string, number>
  fallback?: boolean
  fallback_cause?: string
  applied?: boolean
  apply_reason?: string
  fresh_gate?: ReplayFreshGate
}

/** What the session's failover did in a request, under session_policy.failover. */
export interface ReplayFailoverTrace {
  avoided?: { v: string; until: number; s?: number }[]
  reordered?: boolean
  moved?: { vendor: string; from: string; to: string }
}

/** One attempt of a request's fallback chain (fallback.AttemptOutcome). */
export interface ReplayFallbackAttempt {
  ordinal: number
  model: string
  backend?: string
  /** Not serialized by today's Routers; read when a newer one records it. */
  publisher?: string
  status_code: number
  trigger_class?: string
  retryable?: boolean
  duration_ns?: number
  prompt_tokens?: number
  completion_tokens?: number
  discarded?: boolean
  context_length_exceeded?: boolean
  escalation_failure?: boolean
}

/** The fallback audit a request's record carries as outcome metadata (fallback.ExecutionRecord). */
export interface ReplayFallbackExecution {
  initial_model?: string
  selected_model?: string
  attempts: ReplayFallbackAttempt[]
  total_duration_ns?: number
  final_status?: string
  skipped?: { model: string; reason: string }[]
}

/** One stage's time, in ms from the record's timestamp, once the Router records it. */
export interface ReplayStageTiming {
  stage: string
  start_ms: number
  duration_ms: number
  status?: string
  ttfb_ms?: number
  ttft_ms?: number
}

/** One signal family's call, such as the decision model's batch of questions. */
export interface ReplaySignalCall {
  family: string
  rules?: string[]
  start_ms?: number
  duration_ms?: number
  status?: string
}

/** route_diagnostics.stage_timings, as requested of the Router; absent from today's records. */
export interface ReplayStageTimings {
  version?: number
  stages?: ReplayStageTiming[]
  signal_calls?: ReplaySignalCall[]
  skipped_rules?: Record<string, string>
}

/** The session policy map a record carries: protection's trace, its identity, and the utility and failover entries. */
export interface ReplaySessionPolicyMap {
  identity?: {
    scope?: string
    identity_source?: string
    memory_key_hash?: string
    headers?: { session?: string; conversation?: string; agent?: string }
    session?: { source?: string; status?: string }
    conversation?: { source?: string; status?: string }
    agent?: { source?: string; status?: string }
  }
  mode?: string
  action?: string
  phase?: string
  current_model?: string
  base_selected_model?: string
  selected_model?: string
  final_model?: string
  active_tool_loop?: boolean
  hard_locked?: boolean
  memory_turn_count?: number
  switch_count?: number
  idle_known?: boolean
  idle_for_seconds?: number
  idle_expired?: boolean
  cache_warmth?: number
  switch_margin?: number
  candidate_models?: string[]
  final_scores?: Record<string, number>
  switch_gate?: {
    mode?: string
    decision?: string
    applied?: boolean
    suppression_reason?: string
    regression_streak?: number
    recovery_streak?: number
  }
  utility?: ReplayPolicyTrace
  failover?: ReplayFailoverTrace
}

/** A record as the replay reads it, from the list API's lean form (showDetails=false). */
export type ReplayRecord = Omit<InsightsRecord, 'session_policy'> & {
  session_policy?: ReplaySessionPolicyMap
  reasoning_effort_source?: string
  ladder_move?: string
  cache_write_tokens?: number
  route_diagnostics?: InsightsRecord['route_diagnostics'] & {
    decision_ranking?: {
      strategy?: string
      decided_by?: string
      winner?: string
      candidates?: number
      runner_up?: string
      fallback_reason?: string
    }
    memory_backend?: string
    memory_status?: string
    memory_fail_open?: boolean
    stage_timings?: ReplayStageTimings
  }
}
