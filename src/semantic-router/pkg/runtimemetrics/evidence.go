package runtimemetrics

import "time"

// Scheduling is an explicitly model-scoped scheduler observation. Endpoints
// must own that model's pool. It is analysis evidence, not a reservation or a
// request-conditioned estimate. Missing capabilities remain unavailable.
// Adapters translate backend wire formats into these neutral types.
type Scheduling struct {
	Status     string         `json:"status"`
	Scope      string         `json:"scope"`
	Ranks      []Rank         `json:"ranks,omitempty"`
	ObservedAt *time.Time     `json:"observed_at,omitempty"`
	Mode       SchedulingMode `json:"mode"`
}

// SchedulingMode records whether observations describe binding, shadow
// prediction or active scheduling. Presence alone does not imply enforcement.
type SchedulingMode struct {
	BindingOnly            *bool    `json:"binding_only,omitempty"`
	GlobalQueue            *bool    `json:"global_queue,omitempty"`
	PredictionMode         string   `json:"prediction_mode,omitempty"`
	TokenCountMode         string   `json:"token_count_mode,omitempty"`
	RetainedRequests       *uint64  `json:"retained_requests,omitempty"`
	ReturnProfileKeys      *uint64  `json:"return_time_profile_keys,omitempty"`
	OutputProfileKeys      *uint64  `json:"output_length_profile_keys,omitempty"`
	ResumeOrder            string   `json:"resume_order,omitempty"`
	CrossRankHeadroomRatio *float64 `json:"cross_rank_headroom_ratio,omitempty"`
	UsageTrackingSaturated *bool    `json:"usage_tracking_saturated,omitempty"`
	TokenCountVerification *uint64  `json:"token_count_verification_settlements,omitempty"`
	TokenCountModelPools   []string `json:"token_count_model_pools,omitempty"`
}

// Rank preserves DP identity and units; rank-local capacities must not be
// summed as independent replicas. Backend freshness does not describe the
// age of rolling windows or the applicability of individual Program forecasts.
type Rank struct {
	TargetID                       string            `json:"target_id"`
	DPRank                         *uint64           `json:"dp_rank,omitempty"`
	CapacityTokens                 *uint64           `json:"configured_token_capacity,omitempty"`
	EstimatedUsedTokens            *uint64           `json:"router_estimated_used_tokens,omitempty"`
	HeadroomTokens                 *uint64           `json:"router_estimated_headroom_tokens,omitempty"`
	CapacitySource                 string            `json:"capacity_accounting_source,omitempty"`
	BackendScaledTokens            *uint64           `json:"backend_usage_scaled_tokens,omitempty"`
	KVUsageRatio                   *float64          `json:"backend_kv_usage_ratio,omitempty"`
	BackendRunning                 *uint64           `json:"backend_running_requests,omitempty"`
	BackendWaiting                 *uint64           `json:"backend_waiting_requests,omitempty"`
	ObservationAgeSeconds          *float64          `json:"observation_age_seconds,omitempty"`
	ObservationFresh               *bool             `json:"observation_fresh,omitempty"`
	RouterQueuedRequests           *uint64           `json:"router_queued_requests,omitempty"`
	RouterQueuedPrograms           *uint64           `json:"router_queued_programs,omitempty"`
	RouterInFlightRequests         *uint64           `json:"router_in_flight_requests,omitempty"`
	ActiveReasoning                *uint64           `json:"router_active_reasoning_programs,omitempty"`
	ActiveActing                   *uint64           `json:"router_active_acting_programs,omitempty"`
	PausedReasoning                *uint64           `json:"router_paused_reasoning_programs,omitempty"`
	PausedActing                   *uint64           `json:"router_paused_acting_programs,omitempty"`
	BackendActiveReasoningTokens   *uint64           `json:"backend_active_reasoning_tokens,omitempty"`
	BackendActiveProgramTokens     *uint64           `json:"backend_active_program_tokens,omitempty"`
	TrackedActiveReasoningRequests *uint64           `json:"tracked_active_reasoning_requests,omitempty"`
	ActiveProgramTokenDelta        *float64          `json:"active_program_token_delta_since_observation,omitempty"`
	FuturePauseReliefTokens        *uint64           `json:"future_pause_relief_tokens,omitempty"`
	ActiveActingPrivateTokens      *uint64           `json:"active_acting_private_tokens,omitempty"`
	EstimateMinusBackendUsedTokens *int64            `json:"estimate_minus_backend_used_tokens,omitempty"`
	Rolling                        Window            `json:"rolling"`
	Forecasts                      []ProgramForecast `json:"forecasts,omitempty"`
}

// Window values are means, never TTFT/TPOT percentiles. Sample counts and
// completeness accompany every window so an empty window is not a measured 0.
type Window struct {
	Samples             *uint64  `json:"request_samples,omitempty"`
	ContinuitySamples   *uint64  `json:"continuity_samples,omitempty"`
	TTLPauseSamples     *uint64  `json:"ttl_pause_samples,omitempty"`
	Complete            *bool    `json:"request_window_complete,omitempty"`
	ContinuityComplete  *bool    `json:"continuity_window_complete,omitempty"`
	PromptTokens        *float64 `json:"avg_prompt_tokens,omitempty"`
	CompletionTokens    *float64 `json:"avg_completion_tokens,omitempty"`
	CachedPromptTokens  *float64 `json:"avg_cached_prompt_tokens,omitempty"`
	CachedPromptRatio   *float64 `json:"avg_cached_prompt_ratio,omitempty"`
	ContextGrowthTokens *float64 `json:"avg_context_growth_tokens,omitempty"`
	E2ESeconds          *float64 `json:"avg_e2e_seconds,omitempty"`
	DecodeSeconds       *float64 `json:"avg_decode_seconds,omitempty"`
	RouterQueueSeconds  *float64 `json:"avg_router_queue_seconds,omitempty"`
	RoundsSinceTTLPause *float64 `json:"avg_rounds_since_ttl_pause,omitempty"`
	Throughput          *float64 `json:"request_throughput_per_second,omitempty"`
	ActingTTLSeconds    *float64 `json:"fitted_acting_ttl_seconds,omitempty"`
}

// ProgramForecast deliberately omits Program/user/session/request identifiers.
// These predictions concern existing Programs, not the new selection request.
// They are analysis evidence only: selection must not turn them into a new
// request's token budget or rank models by them.
type ProgramForecast struct {
	OutputTokens                 *uint64  `json:"predicted_output_tokens,omitempty"`
	OutputP50                    *uint64  `json:"predicted_output_p50,omitempty"`
	OutputP95                    *uint64  `json:"predicted_output_p95,omitempty"`
	OutputP99                    *uint64  `json:"predicted_output_p99,omitempty"`
	OutputSupport                *uint64  `json:"output_prediction_support,omitempty"`
	OutputOnlineSupport          *uint64  `json:"output_prediction_online_support,omitempty"`
	OutputBackoffLevel           *uint64  `json:"output_prediction_backoff_level,omitempty"`
	OutputMature                 *bool    `json:"output_prediction_mature,omitempty"`
	OutputSource                 string   `json:"output_prediction_source,omitempty"`
	LastOutputActualTokens       *uint64  `json:"last_output_actual_tokens,omitempty"`
	ReturnProbability            *float64 `json:"predicted_return_probability,omitempty"`
	TTLSecs                      *float64 `json:"predicted_ttl_seconds,omitempty"`
	ReturnSupport                *uint64  `json:"return_prediction_support,omitempty"`
	ReturnOnlineSupport          *uint64  `json:"return_prediction_online_support,omitempty"`
	ReturnBackoffLevel           *uint64  `json:"return_prediction_backoff_level,omitempty"`
	ReturnSource                 string   `json:"return_prediction_source,omitempty"`
	LastReturnActualSeconds      *float64 `json:"last_return_actual_seconds,omitempty"`
	SharedPrefixTokens           *uint64  `json:"shared_prefix_tokens,omitempty"`
	SharedPrefixFreshnessSeconds *float64 `json:"shared_prefix_freshness_remaining_seconds,omitempty"`
	PrivateTokens                *uint64  `json:"private_tokens,omitempty"`
}
