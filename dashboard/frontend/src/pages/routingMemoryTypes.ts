// The Router's routing-memory API (GET /api/v1/observability/routing-memory/...).
// Every field is a label or a number: the API never carries user or assistant
// text, nor a hash that points at it.

export interface ModelStep {
  model: string
  effort?: string | null
}

export interface CostSplit {
  actual: number
  always_keep: number
  always_best: number
  current_mix: number
}

export interface SessionSummary {
  session_ref: string
  harness: string
  recipe: string
  first_at: string
  last_at: string
  /** The memory is still held in the shared store (within its TTL). */
  live: boolean
  turns: number
  requests: number
  segments: number
  cost_usd: CostSplit
  cache: { read_tokens: number; write_tokens: number; savings_usd: number }
  switches: number
  escalations: number
  flaps: number
  fallbacks: number
  /** The turns the session policy recorded, which `fallbacks` count among; absent from older Routers. */
  recorded_turns?: number
  /** The fallbacks whose decision call failed. */
  unavailable_fallbacks?: number
}

export interface SessionListResponse {
  sessions: SessionSummary[]
  next_cursor?: string | null
  /** When the scan this answer comes from finished, RFC 3339; absent from Routers that scan per request. */
  refreshed_at?: string
}

export interface Segment {
  id: number
  type: string
  role0: string
  opened_turn: number
  last_turn: number
  status: string
  turns: number
  model_steps: ModelStep[]
  returns_from: number[]
  /** The last summary line for this segment carried its opening instruction. */
  opener_resolved_last: boolean
}

export type Probabilities = Record<string, number>

export interface UtilityTerms {
  u: number
  quality: number
  tokens: number
  cache: number
  latency: number
  friction: number
  hysteresis: number
}

export interface TurnCost {
  uncached: number
  cache_read: number
  cache_write: number
  output: number
  total: number
}

export interface TurnTrace {
  turn: number
  at: string
  gap_s: number
  segment_id: number
  continuity: Probabilities
  feedback: Probabilities
  /** The largest answer probability. */
  confidence: number
  role: string
  type: string
  complexity: string
  pace: string
  source: 'system_one' | 'fallback' | 'unrecorded' | string
  /** Why a fallback turn fell back: `unavailable`, `unanswered` or `cue`. */
  fallback_cause?: string
  /** Why the session policy did not score the turn, when the Router names it; absent from today's Routers. */
  unscored_reason?: string
  deterministic: {
    tool_results: number
    tool_failures: number
    test: string | null
    retry: boolean
    interrupt: boolean
  }
  cache: {
    prefix_tokens: number
    last_write_at: string | null
    ttl_s: number
    p_warm_at_turn: number
    /** [seconds since the last write, warm probability], at most 8 points. */
    curve: [number, number][]
  }
  utilities: Record<string, UtilityTerms>
  chosen: string
  margin: number
  hysteresis_band: [number, number] | null
  rule_fired: string | null
  step: ModelStep
  requests: number
  cost: TurnCost
  counterfactual: {
    always_keep: { step: ModelStep; cost: number }
    always_best: { step: ModelStep; cost: number }
  }
  outcome: {
    feedback: string | null
    tool_failures: number
    test: string | null
    retry: boolean
    interrupt: boolean
    session_end: boolean
  } | null
  replay_ids: string[]
}

export interface Transition {
  from: ModelStep
  to: ModelStep
  count: number
}

export interface SessionView {
  summary: SessionSummary
  segments: Segment[]
  turns: TurnTrace[]
  transitions: Transition[]
}

export interface FleetView {
  stickiness: {
    turns_bin: string
    sessions: number
    savings_usd_p50: number
    savings_usd_p90: number
  }[]
  switching: {
    group: string
    switch_rate_per_turn: number
    flap_rate_per_turn: number
    escalations_per_turn: number
  }[]
  calibration: {
    answer: 'feedback' | 'continuity' | string
    bin_lo: number
    bin_hi: number
    n: number
    observed_negative_rate: number
  }[]
  regret: { bin_usd: number; turns: number }[]
  fallbacks_rate: number
  memory_errors_rate: number
  /** The rates' denominator: the turns the session policy recorded. Absent from older Routers. */
  recorded_turns?: number
  /** Turns it recorded nothing for, such as those before the policy was on. */
  unrecorded_turns?: number
  /** The share of recorded turns whose decision call failed. */
  unavailable_rate?: number
  /** When the scan this answer comes from finished, RFC 3339; absent from Routers that scan per request. */
  refreshed_at?: string
}
