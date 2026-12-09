package vllmrouter

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

const schedulingScope = "operator_declared_model/rank"

// The wire types below mirror vllm-router's /scheduling/diagnostics payload.
// They are private so vendor field names cannot leak past this package.

type wireDiagnostics struct {
	Enabled                *bool       `json:"enabled"`
	BindingOnly            *bool       `json:"binding_only"`
	GlobalQueue            *bool       `json:"global_queue"`
	PredictionMode         string      `json:"prediction_mode"`
	TokenCountMode         string      `json:"token_count_mode"`
	RetainedRequests       *uint64     `json:"retained_requests"`
	ReturnProfileKeys      *uint64     `json:"return_time_profile_keys"`
	OutputProfileKeys      *uint64     `json:"output_length_profile_keys"`
	ResumeOrder            string      `json:"resume_order"`
	CrossRankHeadroomRatio *float64    `json:"cross_rank_headroom_ratio"`
	UsageTrackingSaturated *bool       `json:"usage_tracking_saturated"`
	TokenCountVerification *uint64     `json:"token_count_verification_settlements"`
	TokenCountModelPools   []string    `json:"token_count_model_pools"`
	Ranks                  *[]wireRank `json:"ranks"`
}

type wireRank struct {
	TargetID                string        `json:"target_id"`
	DPRank                  *uint64       `json:"dp_rank"`
	ConfiguredTokenCapacity *uint64       `json:"configured_token_capacity"`
	RouterEstimatedUsed     *uint64       `json:"router_estimated_used_tokens"`
	RouterEstimatedHeadroom *uint64       `json:"router_estimated_headroom_tokens"`
	CapacityAccountingSrc   string        `json:"capacity_accounting_source"`
	VLLMUsageScaledTokens   *uint64       `json:"vllm_usage_scaled_tokens"`
	ObservedActiveReasoning *uint64       `json:"observed_active_reasoning_tokens"`
	ObservedActiveProgram   *uint64       `json:"observed_active_program_tokens"`
	TrackedActiveReasoning  *uint64       `json:"tracked_active_reasoning_requests"`
	ActiveProgramTokenDelta *float64      `json:"active_program_token_delta_since_observation"`
	FuturePauseRelief       *uint64       `json:"future_pause_relief_tokens"`
	ActiveActingPrivate     *uint64       `json:"active_acting_private_tokens"`
	RouterMinusVLLMUsed     *int64        `json:"router_minus_vllm_used_tokens"`
	ActiveReasoningPrograms *uint64       `json:"router_active_reasoning_programs"`
	ActiveActingPrograms    *uint64       `json:"router_active_acting_programs"`
	PausedReasoningPrograms *uint64       `json:"router_paused_reasoning_programs"`
	PausedActingPrograms    *uint64       `json:"router_paused_acting_programs"`
	RouterInFlight          *uint64       `json:"router_in_flight_requests"`
	RouterQueuedPrograms    *uint64       `json:"router_queued_programs"`
	RouterQueuedRequests    *uint64       `json:"router_queued_requests"`
	VLLMKVCacheUsage        *float64      `json:"vllm_kv_cache_usage"`
	VLLMRunning             *uint64       `json:"vllm_running_requests"`
	VLLMWaiting             *uint64       `json:"vllm_waiting_requests"`
	ObservationAgeSeconds   *float64      `json:"observation_age_seconds"`
	ObservationFresh        *bool         `json:"observation_fresh"`
	Rolling                 wireRolling   `json:"rolling"`
	Programs                []wireProgram `json:"programs"`
}

type wireRolling struct {
	Samples             *uint64  `json:"request_samples"`
	ContinuitySamples   *uint64  `json:"continuity_samples"`
	TTLPauseSamples     *uint64  `json:"ttl_pause_samples"`
	Complete            *bool    `json:"request_window_complete"`
	ContinuityComplete  *bool    `json:"continuity_window_complete"`
	PromptTokens        *float64 `json:"avg_prompt_tokens"`
	CompletionTokens    *float64 `json:"avg_completion_tokens"`
	CachedPromptTokens  *float64 `json:"avg_cached_prompt_tokens"`
	CachedPromptRatio   *float64 `json:"avg_cached_prompt_ratio"`
	ContextGrowthTokens *float64 `json:"avg_context_growth_tokens"`
	E2ESeconds          *float64 `json:"avg_e2e_seconds"`
	DecodeSeconds       *float64 `json:"avg_decode_seconds"`
	RouterQueueSeconds  *float64 `json:"avg_router_queue_seconds"`
	RoundsSinceTTLPause *float64 `json:"avg_rounds_since_ttl_pause"`
	Throughput          *float64 `json:"request_throughput_per_second"`
	ActingTTLSeconds    *float64 `json:"fitted_acting_ttl_seconds"`
}

// wireProgram carries no Program, session, task or request identifier: the
// decoder never reads them, so they cannot reach analysis output.
type wireProgram struct {
	OutputTokens                 *uint64  `json:"predicted_output_tokens"`
	OutputP50                    *uint64  `json:"predicted_output_p50"`
	OutputP95                    *uint64  `json:"predicted_output_p95"`
	OutputP99                    *uint64  `json:"predicted_output_p99"`
	OutputSupport                *uint64  `json:"output_prediction_support"`
	OutputOnlineSupport          *uint64  `json:"output_prediction_online_support"`
	OutputBackoffLevel           *uint64  `json:"output_prediction_backoff_level"`
	OutputMature                 *bool    `json:"output_prediction_mature"`
	OutputSource                 string   `json:"output_prediction_source"`
	LastOutputActualTokens       *uint64  `json:"last_output_actual_tokens"`
	ReturnProbability            *float64 `json:"predicted_return_probability"`
	TTLSecs                      *float64 `json:"predicted_ttl_seconds"`
	ReturnSupport                *uint64  `json:"return_prediction_support"`
	ReturnOnlineSupport          *uint64  `json:"return_prediction_online_support"`
	ReturnBackoffLevel           *uint64  `json:"return_prediction_backoff_level"`
	ReturnSource                 string   `json:"return_prediction_source"`
	LastReturnActualSeconds      *float64 `json:"last_return_actual_seconds"`
	SharedPrefixTokens           *uint64  `json:"shared_prefix_tokens"`
	SharedPrefixFreshnessSeconds *float64 `json:"shared_prefix_freshness_remaining_seconds"`
	PrivateTokens                *uint64  `json:"private_tokens"`
}

func decodeScheduling(body []byte) (runtimemetrics.Scheduling, error) {
	var wire wireDiagnostics
	if err := json.Unmarshal(body, &wire); err != nil || wire.Enabled == nil {
		return runtimemetrics.Scheduling{}, fmt.Errorf("invalid scheduler diagnostics")
	}
	result := runtimemetrics.Scheduling{Scope: schedulingScope, Status: "disabled"}
	result.Mode = runtimemetrics.SchedulingMode{
		BindingOnly: wire.BindingOnly, GlobalQueue: wire.GlobalQueue,
		PredictionMode: wire.PredictionMode, TokenCountMode: wire.TokenCountMode,
		RetainedRequests: wire.RetainedRequests, ReturnProfileKeys: wire.ReturnProfileKeys,
		OutputProfileKeys: wire.OutputProfileKeys, ResumeOrder: wire.ResumeOrder,
		CrossRankHeadroomRatio: wire.CrossRankHeadroomRatio,
		UsageTrackingSaturated: wire.UsageTrackingSaturated,
		TokenCountVerification: wire.TokenCountVerification,
		TokenCountModelPools:   wire.TokenCountModelPools,
	}
	// cross_rank_headroom_ratio is a multiplier (commonly >1), not a [0,1] fraction.
	if !validNumber(wire.CrossRankHeadroomRatio, false) {
		return runtimemetrics.Scheduling{}, fmt.Errorf("invalid scheduler ratio")
	}
	if !*wire.Enabled {
		return result, nil
	}
	if wire.Ranks == nil {
		return runtimemetrics.Scheduling{}, fmt.Errorf("missing scheduler ranks")
	}
	result.Status = "available"
	ids := map[string]bool{}
	for _, item := range *wire.Ranks {
		rank := item.neutral()
		if rank.TargetID == "" || ids[rank.TargetID] {
			return runtimemetrics.Scheduling{}, fmt.Errorf("invalid scheduler rank identity")
		}
		ids[rank.TargetID] = true
		if err := validateRank(rank); err != nil {
			return runtimemetrics.Scheduling{}, err
		}
		result.Ranks = append(result.Ranks, rank)
	}
	return result, nil
}

// neutral maps vendor names to backend-neutral evidence. Struct conversion
// ignores tags, so wireRolling and wireProgram must keep their field sets in
// step with runtimemetrics.Window and runtimemetrics.ProgramForecast.
func (r wireRank) neutral() runtimemetrics.Rank {
	rank := runtimemetrics.Rank{
		TargetID: r.TargetID, DPRank: r.DPRank,
		CapacityTokens: r.ConfiguredTokenCapacity, EstimatedUsedTokens: r.RouterEstimatedUsed,
		HeadroomTokens: r.RouterEstimatedHeadroom, CapacitySource: r.CapacityAccountingSrc,
		BackendScaledTokens: r.VLLMUsageScaledTokens, KVUsageRatio: r.VLLMKVCacheUsage,
		BackendRunning: r.VLLMRunning, BackendWaiting: r.VLLMWaiting,
		ObservationAgeSeconds: r.ObservationAgeSeconds, ObservationFresh: r.ObservationFresh,
		RouterQueuedRequests: r.RouterQueuedRequests, RouterQueuedPrograms: r.RouterQueuedPrograms,
		RouterInFlightRequests: r.RouterInFlight,
		ActiveReasoning:        r.ActiveReasoningPrograms, ActiveActing: r.ActiveActingPrograms,
		PausedReasoning: r.PausedReasoningPrograms, PausedActing: r.PausedActingPrograms,
		BackendActiveReasoningTokens:   r.ObservedActiveReasoning,
		BackendActiveProgramTokens:     r.ObservedActiveProgram,
		TrackedActiveReasoningRequests: r.TrackedActiveReasoning,
		ActiveProgramTokenDelta:        r.ActiveProgramTokenDelta,
		FuturePauseReliefTokens:        r.FuturePauseRelief,
		ActiveActingPrivateTokens:      r.ActiveActingPrivate,
		EstimateMinusBackendUsedTokens: r.RouterMinusVLLMUsed,
		Rolling:                        runtimemetrics.Window(r.Rolling),
	}
	for _, program := range r.Programs {
		rank.Forecasts = append(rank.Forecasts, runtimemetrics.ProgramForecast(program))
	}
	return rank
}

func validNumber(v *float64, ratio bool) bool {
	return v == nil || (!math.IsNaN(*v) && !math.IsInf(*v, 0) && *v >= 0 && (!ratio || *v <= 1))
}

func validFinite(v *float64) bool {
	return v == nil || (!math.IsNaN(*v) && !math.IsInf(*v, 0))
}

func validateRank(r runtimemetrics.Rank) error {
	for _, v := range []*float64{r.ObservationAgeSeconds, r.Rolling.PromptTokens, r.Rolling.CompletionTokens, r.Rolling.CachedPromptTokens, r.Rolling.ContextGrowthTokens, r.Rolling.E2ESeconds, r.Rolling.DecodeSeconds, r.Rolling.RouterQueueSeconds, r.Rolling.RoundsSinceTTLPause, r.Rolling.Throughput, r.Rolling.ActingTTLSeconds} {
		if !validNumber(v, false) {
			return fmt.Errorf("invalid scheduler measurement")
		}
	}
	if !validNumber(r.KVUsageRatio, true) || !validNumber(r.Rolling.CachedPromptRatio, true) {
		return fmt.Errorf("invalid scheduler ratio")
	}
	if !validFinite(r.ActiveProgramTokenDelta) {
		return fmt.Errorf("invalid scheduler measurement")
	}
	for _, f := range r.Forecasts {
		if !validNumber(f.ReturnProbability, true) || !validNumber(f.TTLSecs, false) ||
			!validNumber(f.SharedPrefixFreshnessSeconds, false) || !validNumber(f.LastReturnActualSeconds, false) {
			return fmt.Errorf("invalid Program forecast")
		}
	}
	return nil
}
