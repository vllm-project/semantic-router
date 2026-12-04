package runtimemetrics

import (
	"encoding/json"
	"fmt"
	"math"
	"time"
)

// Scheduling is an explicitly model-scoped scheduler observation. Endpoints
// must own that model's pool. It is analysis evidence, not a reservation or a
// request-conditioned estimate. Missing capabilities remain unavailable.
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
	BindingOnly       *bool   `json:"binding_only,omitempty"`
	GlobalQueue       *bool   `json:"global_queue,omitempty"`
	PredictionMode    string  `json:"prediction_mode,omitempty"`
	TokenCountMode    string  `json:"token_count_mode,omitempty"`
	RetainedRequests  *uint64 `json:"retained_requests,omitempty"`
	ReturnProfileKeys *uint64 `json:"return_time_profile_keys,omitempty"`
	OutputProfileKeys *uint64 `json:"output_length_profile_keys,omitempty"`
}

// Rank preserves DP identity and units; rank-local capacities must not be
// summed as independent replicas. Backend freshness does not describe the
// age of rolling windows or the applicability of individual Program forecasts.
type Rank struct {
	TargetID              string            `json:"target_id"`
	DPRank                *uint64           `json:"dp_rank,omitempty"`
	CapacityTokens        *uint64           `json:"configured_token_capacity,omitempty"`
	EstimatedUsedTokens   *uint64           `json:"router_estimated_used_tokens,omitempty"`
	HeadroomTokens        *uint64           `json:"router_estimated_headroom_tokens,omitempty"`
	CapacitySource        string            `json:"capacity_accounting_source,omitempty"`
	BackendScaledTokens   *uint64           `json:"backend_usage_scaled_tokens,omitempty"`
	KVUsageRatio          *float64          `json:"backend_kv_usage_ratio,omitempty"`
	BackendRunning        *uint64           `json:"backend_running_requests,omitempty"`
	BackendWaiting        *uint64           `json:"backend_waiting_requests,omitempty"`
	ObservationAgeSeconds *float64          `json:"observation_age_seconds,omitempty"`
	ObservationFresh      *bool             `json:"observation_fresh,omitempty"`
	RouterQueuedRequests  *uint64           `json:"router_queued_requests,omitempty"`
	ActiveReasoning       *uint64           `json:"router_active_reasoning_programs,omitempty"`
	ActiveActing          *uint64           `json:"router_active_acting_programs,omitempty"`
	PausedReasoning       *uint64           `json:"router_paused_reasoning_programs,omitempty"`
	PausedActing          *uint64           `json:"router_paused_acting_programs,omitempty"`
	Rolling               Window            `json:"rolling"`
	Forecasts             []ProgramForecast `json:"forecasts,omitempty"`
}

// Window values are means, never TTFT/TPOT percentiles. Sample counts and
// completeness accompany every window so an empty window is not a measured 0.
type Window struct {
	Samples             *uint64  `json:"request_samples,omitempty"`
	ContinuitySamples   *uint64  `json:"continuity_samples,omitempty"`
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
	Throughput          *float64 `json:"request_throughput_per_second,omitempty"`
	ActingTTLSeconds    *float64 `json:"fitted_acting_ttl_seconds,omitempty"`
}

// ProgramForecast deliberately omits Program/user/session/request identifiers.
// These predictions concern existing Programs, not the new selection request.
// Consumers must not turn their average into a new request's token budget.
type ProgramForecast struct {
	OutputTokens                 *uint64  `json:"predicted_output_tokens,omitempty"`
	OutputP50                    *uint64  `json:"predicted_output_p50,omitempty"`
	OutputP95                    *uint64  `json:"predicted_output_p95,omitempty"`
	OutputP99                    *uint64  `json:"predicted_output_p99,omitempty"`
	OutputSupport                *uint64  `json:"output_prediction_support,omitempty"`
	OutputMature                 *bool    `json:"output_prediction_mature,omitempty"`
	OutputSource                 string   `json:"output_prediction_source,omitempty"`
	ReturnProbability            *float64 `json:"predicted_return_probability,omitempty"`
	TTLSecs                      *float64 `json:"predicted_ttl_seconds,omitempty"`
	ReturnSupport                *uint64  `json:"return_prediction_support,omitempty"`
	ReturnSource                 string   `json:"return_prediction_source,omitempty"`
	SharedPrefixTokens           *uint64  `json:"shared_prefix_tokens,omitempty"`
	SharedPrefixFreshnessSeconds *float64 `json:"shared_prefix_freshness_remaining_seconds,omitempty"`
	PrivateTokens                *uint64  `json:"private_tokens,omitempty"`
}

func decodeScheduling(body []byte) (Scheduling, error) {
	var wire struct {
		SchedulingMode
		Enabled *bool `json:"enabled"`
		Ranks   *[]struct {
			Rank
			Programs     []ProgramForecast `json:"programs"`
			KV           *float64          `json:"vllm_kv_cache_usage"`
			Running      *uint64           `json:"vllm_running_requests"`
			Waiting      *uint64           `json:"vllm_waiting_requests"`
			ScaledTokens *uint64           `json:"vllm_usage_scaled_tokens"`
		} `json:"ranks"`
	}
	if err := json.Unmarshal(body, &wire); err != nil || wire.Enabled == nil {
		return Scheduling{}, fmt.Errorf("invalid scheduler diagnostics")
	}
	result := Scheduling{Scope: "operator_declared_model/rank", Status: "disabled"}
	result.Mode = wire.SchedulingMode
	if !*wire.Enabled {
		return result, nil
	}
	if wire.Ranks == nil {
		return Scheduling{}, fmt.Errorf("missing scheduler ranks")
	}
	result.Status = "available"
	ids := map[string]bool{}
	for _, item := range *wire.Ranks {
		rank := item.Rank
		rank.KVUsageRatio, rank.BackendRunning, rank.BackendWaiting = item.KV, item.Running, item.Waiting
		rank.BackendScaledTokens = item.ScaledTokens
		if rank.TargetID == "" || ids[rank.TargetID] {
			return Scheduling{}, fmt.Errorf("invalid scheduler rank identity")
		}
		ids[rank.TargetID] = true
		rank.Forecasts = item.Programs
		if err := validateRank(rank); err != nil {
			return Scheduling{}, err
		}
		result.Ranks = append(result.Ranks, rank)
	}
	return result, nil
}

func validNumber(v *float64, ratio bool) bool {
	return v == nil || (!math.IsNaN(*v) && !math.IsInf(*v, 0) && *v >= 0 && (!ratio || *v <= 1))
}
func validateRank(r Rank) error {
	for _, v := range []*float64{r.ObservationAgeSeconds, r.Rolling.PromptTokens, r.Rolling.CompletionTokens, r.Rolling.CachedPromptTokens, r.Rolling.ContextGrowthTokens, r.Rolling.E2ESeconds, r.Rolling.DecodeSeconds, r.Rolling.RouterQueueSeconds, r.Rolling.Throughput, r.Rolling.ActingTTLSeconds} {
		if !validNumber(v, false) {
			return fmt.Errorf("invalid scheduler measurement")
		}
	}
	if !validNumber(r.KVUsageRatio, true) || !validNumber(r.Rolling.CachedPromptRatio, true) {
		return fmt.Errorf("invalid scheduler ratio")
	}
	for _, f := range r.Forecasts {
		if !validNumber(f.ReturnProbability, true) || !validNumber(f.TTLSecs, false) || !validNumber(f.SharedPrefixFreshnessSeconds, false) {
			return fmt.Errorf("invalid Program forecast")
		}
	}
	return nil
}
