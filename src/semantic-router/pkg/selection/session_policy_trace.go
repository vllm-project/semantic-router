package selection

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"

// SessionPolicyTrace is the auditable output of the session-aware policy.
// It records the facts and costs used to decide whether an agentic session may
// switch models, so replay and experiments can reconstruct every stay/switch.
type SessionPolicyTrace struct {
	Algorithm  string
	BaseMethod string

	SessionID string
	UserID    string
	Phase     AgenticPhase

	CurrentModel      string
	BaseSelectedModel string
	SelectedModel     string

	TurnIndex                   int
	MemoryTurnCount             int
	SwitchCount                 int
	LastDecisionName            string
	MemoryPromptTokens          int64
	MemoryCachedTokens          int64
	MemoryEstimatedCachedTokens int64
	MemoryEstimatedCacheSavings float64
	LastCacheAccountingSource   string

	ActiveToolLoop bool
	IdleKnown      bool
	IdleForSeconds float64
	IdleExpired    bool

	ExplicitRelease bool

	HasNonPortableContext    bool
	NonPortableContextReason string
	DecisionDrift            bool
	// LoopRelease is why a tool loop was let go of the candidate its session
	// held (a LoopRelease constant), empty while it holds it.
	LoopRelease string

	HardLocked     bool
	HardLockReason string
	DecisionReason string
	MissingSignals []string

	ContinuationMass              float64
	RemainingTurnPrior            float64
	RemainingTurnPriorOK          bool
	RemainingTurnsEstimate        float64
	RemainingTurnPriorSource      string
	RemainingTurnPriorSampleCount int
	RemainingTurnPriorRejected    string
	CacheWarmth                   float64
	CacheWarmthOK                 bool
	SwitchMargin                  float64
	StayBias                      float64

	// CandidateModels records eligibility independently of sparse selector scores.
	CandidateModels []string
	BaseScores      map[string]float64
	FinalScores     map[string]float64
	CandidateTraces map[string]SessionCandidateTrace

	// SwitchGate explains the evidence-calibrated gate verdict when the gate
	// evaluated this decision. Nil means the gate did not run.
	SwitchGate       *SessionSwitchGateTrace
	RescueSwitchGate *SessionSwitchGateTrace

	// CacheEconomics prices the switch the routing proposed against the
	// prompt cache it would throw away. Nil means no switch was priced.
	CacheEconomics *CacheSwitchEconomics

	// RuntimeManifest and RuntimeDispatchPlan record the vLLM Router execution
	// capabilities and affinity mapping evaluated for this session turn.
	RuntimeManifest     *runtimemetrics.CapabilityManifest
	RuntimeDispatchPlan *runtimemetrics.DispatchPlan
}

// SessionSwitchGateTrace records why trajectory evidence allowed or suppressed
// a switch, so replay can reconstruct the verdict without hidden reasoning.
type SessionSwitchGateTrace struct {
	CalibrationID     string
	CurrentModel      string
	ProposedModel     string
	FinalModel        string
	Applied           bool
	ApplicationReason string
	Source            string
	EvidenceVersion   string
	Mode              string
	Decision          string
	Reason            string
	Origin            string
	Enforced          bool

	RegressionStreak int
	RecoveryStreak   int
	Trend            float64

	ConfidenceTrend      float64
	CostTrend            float64
	LatencyTrend         float64
	ConfidenceTrendKnown bool
	CostTrendKnown       bool
	LatencyTrendKnown    bool

	AttributableCount int
	MissingCount      int
	WindowCount       int
	ColdStart         bool

	SwitchesInWindow       int
	SecondsSinceLastSwitch float64
	LastSwitchKnown        bool
}

// SessionCandidateTrace captures the per-model decomposition used by
// SessionPolicyTrace.
type SessionCandidateTrace struct {
	Current bool

	BaseScore  float64
	FinalScore float64

	SelectorDelta            float64
	QualityGap               float64
	HandoffPenalty           float64
	PrefixCacheBenefit       float64
	PrefixCachePenalty       float64
	ToolLoopPenalty          float64
	SwitchHistoryPenalty     float64
	RuntimeSwitchCostPenalty float64
	FrontierCostMultiplier   float64
	NetSwitchAdvantage       float64

	CacheEconomics   *CacheSwitchEconomics
	RuntimeExecution *runtimemetrics.CandidateExecutionEstimate
}

// ToMap converts the trace into a JSON-friendly representation for packages
// that should not import selection types into their storage schema.
func (t *SessionPolicyTrace) ToMap() map[string]interface{} {
	if t == nil {
		return nil
	}
	out := map[string]interface{}{
		"algorithm":                         t.Algorithm,
		"base_method":                       t.BaseMethod,
		"session_id":                        t.SessionID,
		"user_id":                           t.UserID,
		"phase":                             string(t.Phase),
		"current_model":                     t.CurrentModel,
		"base_selected_model":               t.BaseSelectedModel,
		"selected_model":                    t.SelectedModel,
		"turn_index":                        t.TurnIndex,
		"memory_turn_count":                 t.MemoryTurnCount,
		"switch_count":                      t.SwitchCount,
		"last_decision_name":                t.LastDecisionName,
		"memory_prompt_tokens":              t.MemoryPromptTokens,
		"memory_cached_tokens":              t.MemoryCachedTokens,
		"memory_estimated_cached_tokens":    t.MemoryEstimatedCachedTokens,
		"memory_estimated_cache_savings":    t.MemoryEstimatedCacheSavings,
		"last_cache_accounting_source":      t.LastCacheAccountingSource,
		"active_tool_loop":                  t.ActiveToolLoop,
		"idle_known":                        t.IdleKnown,
		"idle_for_seconds":                  t.IdleForSeconds,
		"idle_expired":                      t.IdleExpired,
		"explicit_release":                  t.ExplicitRelease,
		"has_non_portable_context":          t.HasNonPortableContext,
		"non_portable_context_reason":       t.NonPortableContextReason,
		"decision_drift":                    t.DecisionDrift,
		"hard_locked":                       t.HardLocked,
		"hard_lock_reason":                  t.HardLockReason,
		"decision_reason":                   t.DecisionReason,
		"missing_signals":                   append([]string(nil), t.MissingSignals...),
		"continuation_mass":                 t.ContinuationMass,
		"remaining_turn_prior":              t.RemainingTurnPrior,
		"remaining_turn_prior_ok":           t.RemainingTurnPriorOK,
		"remaining_turns_estimate":          t.RemainingTurnsEstimate,
		"remaining_turn_prior_source":       t.RemainingTurnPriorSource,
		"remaining_turn_prior_sample_count": t.RemainingTurnPriorSampleCount,
		"remaining_turn_prior_rejected":     t.RemainingTurnPriorRejected,
		"cache_warmth":                      t.CacheWarmth,
		"cache_warmth_ok":                   t.CacheWarmthOK,
		"switch_margin":                     t.SwitchMargin,
		"stay_bias":                         t.StayBias,
		"candidate_models":                  append([]string(nil), t.CandidateModels...),
		"base_scores":                       cloneScores(t.BaseScores),
		"final_scores":                      cloneScores(t.FinalScores),
	}
	if len(t.CandidateTraces) > 0 {
		candidates := make(map[string]interface{}, len(t.CandidateTraces))
		for model, trace := range t.CandidateTraces {
			candidate := map[string]interface{}{
				"current":                  trace.Current,
				"base_score":               trace.BaseScore,
				"final_score":              trace.FinalScore,
				"selector_delta":           trace.SelectorDelta,
				"quality_gap":              trace.QualityGap,
				"handoff_penalty":          trace.HandoffPenalty,
				"prefix_cache_benefit":     trace.PrefixCacheBenefit,
				"prefix_cache_penalty":     trace.PrefixCachePenalty,
				"tool_loop_penalty":        trace.ToolLoopPenalty,
				"switch_history_penalty":   trace.SwitchHistoryPenalty,
				"frontier_cost_multiplier": trace.FrontierCostMultiplier,
				"net_switch_advantage":     trace.NetSwitchAdvantage,
			}
			if trace.RuntimeSwitchCostPenalty != 0 {
				candidate["runtime_switch_cost_penalty"] = trace.RuntimeSwitchCostPenalty
			}
			if trace.CacheEconomics != nil {
				candidate["cache_economics"] = trace.CacheEconomics.ToMap()
			}
			if trace.RuntimeExecution != nil {
				candidate["runtime_execution"] = runtimeEstimateToMap(trace.RuntimeExecution)
			}
			candidates[model] = candidate
		}
		out["candidate_traces"] = candidates
	}
	if t.LoopRelease != "" {
		out["loop_release"] = t.LoopRelease
	}
	if t.CacheEconomics != nil {
		out["cache_economics"] = t.CacheEconomics.ToMap()
	}
	if t.SwitchGate != nil {
		out["switch_gate"] = t.SwitchGate.ToMap()
	}
	if t.RescueSwitchGate != nil {
		out["rescue_switch_gate"] = t.RescueSwitchGate.ToMap()
	}
	if t.RuntimeManifest != nil {
		out["runtime_manifest"] = runtimeManifestToMap(t.RuntimeManifest)
	}
	if t.RuntimeDispatchPlan != nil {
		out["runtime_dispatch_plan"] = runtimeDispatchPlanToMap(t.RuntimeDispatchPlan)
	}
	return out
}

func runtimeEstimateToMap(est *runtimemetrics.CandidateExecutionEstimate) map[string]interface{} {
	if est == nil {
		return nil
	}
	out := map[string]interface{}{
		"logical_model":          est.LogicalModel,
		"served_model":           est.ServedModel,
		"state":                  string(est.State),
		"provenance_source":      string(est.Provenance.Source),
		"queue_saturation_risk":  est.QueueSaturationRisk,
		"kv_saturation_risk":     est.KVSaturationRisk,
		"circuit_break_risk":     est.CircuitBreakRisk,
		"slo_violation_risk":     est.SLOViolationRisk,
		"composite_risk_score":   est.CompositeRiskScore,
		"uncertainty":            est.Uncertainty,
		"confidence":             est.Confidence,
		"calibration_applied":    est.CalibrationApplied,
	}
	if est.ExpectedQueueDelayMs != nil {
		out["expected_queue_delay_ms"] = *est.ExpectedQueueDelayMs
	}
	if est.ExpectedPrefillMs != nil {
		out["expected_prefill_ms"] = *est.ExpectedPrefillMs
	}
	if est.ExpectedDecodeMs != nil {
		out["expected_decode_ms"] = *est.ExpectedDecodeMs
	}
	if est.ExpectedTTFTMs != nil {
		out["expected_ttft_ms"] = *est.ExpectedTTFTMs
	}
	if est.ExpectedTPOTMs != nil {
		out["expected_tpot_ms"] = *est.ExpectedTPOTMs
	}
	if est.ExpectedCompletionMs != nil {
		out["expected_completion_ms"] = *est.ExpectedCompletionMs
	}
	if est.EffectivePrefixReuseRatio != nil {
		out["effective_prefix_reuse_ratio"] = *est.EffectivePrefixReuseRatio
	}
	if est.SwitchingCost != nil {
		out["switching_cost"] = map[string]interface{}{
			"from_model":                    est.SwitchingCost.FromModel,
			"to_model":                      est.SwitchingCost.ToModel,
			"is_switch":                     est.SwitchingCost.IsSwitch,
			"estimated_lost_cached_tokens":  est.SwitchingCost.EstimatedLostCachedTokens,
			"cold_prefill_latency_ms":       est.SwitchingCost.ColdPrefillLatencyMs,
			"queue_contention_penalty_ms":   est.SwitchingCost.QueueContentionPenaltyMs,
			"warm_state_loss_score":         est.SwitchingCost.WarmStateLossScore,
			"context_transfer_overhead_ms":  est.SwitchingCost.ContextTransferOverheadMs,
			"expected_total_switch_cost_ms": est.SwitchingCost.ExpectedTotalSwitchCostMs,
			"normalized_switch_penalty":     est.SwitchingCost.NormalizedSwitchPenalty,
			"cache_loss_already_priced":     est.SwitchingCost.CacheLossAlreadyPriced,
			"non_cache_execution_penalty":   est.SwitchingCost.NonCacheExecutionPenalty,
			"confidence":                    est.SwitchingCost.Confidence,
		}
	}
	return out
}

func runtimeManifestToMap(m *runtimemetrics.CapabilityManifest) map[string]interface{} {
	if m == nil {
		return nil
	}
	out := map[string]interface{}{
		"adapter_type":                m.AdapterType,
		"router_policy":               m.RouterPolicy,
		"multi_instance_router":       m.MultiInstanceRouter,
		"router_instances_configured": m.RouterInstancesConfigured,
		"router_instances_healthy":    m.RouterInstancesHealthy,
		"worker_scrape_enabled":       m.WorkerScrapeEnabled,
		"get_loads_enabled":           m.GetLoadsEnabled,
		"router_prometheus_enabled":   m.RouterPrometheusEnabled,
		"scheduling_enabled":          m.SchedulingEnabled,
		"feedback_loop_enabled":       m.FeedbackLoopEnabled,
	}
	if len(m.DegradedCapabilities) > 0 {
		out["degraded_capabilities"] = append([]string(nil), m.DegradedCapabilities...)
	}
	return out
}

func runtimeDispatchPlanToMap(p *runtimemetrics.DispatchPlan) map[string]interface{} {
	if p == nil {
		return nil
	}
	out := map[string]interface{}{
		"logical_model":            p.LogicalModel,
		"served_model_id":          p.ServedModelID,
		"model_id_mapped":          p.ModelIDMapped,
		"router_policy":            string(p.RouterPolicy),
		"affinity_strength":        string(p.AffinityStrength),
		"affinity_key":             p.AffinityKey,
		"prefix_hash":              p.PrefixHash,
		"disaggregated_pool":       p.DisaggregatedPool,
		"disaggregated_complete":   p.DisaggregatedComplete,
		"healthy_regular_replicas": p.HealthyRegularReplicas,
		"open_circuit_workers":     p.OpenCircuitWorkers,
		"continuity_preserved":     p.ContinuityPreserved,
		"worker_pinning_attempted": p.WorkerPinningAttempted,
	}
	if len(p.Headers) > 0 {
		headers := make(map[string]string, len(p.Headers))
		for k, v := range p.Headers {
			headers[k] = v
		}
		out["headers"] = headers
	}
	if len(p.Notes) > 0 {
		out["notes"] = append([]string(nil), p.Notes...)
	}
	return out
}

func (g *SessionSwitchGateTrace) ToMap() map[string]interface{} {
	return map[string]interface{}{
		"evidence_version": g.EvidenceVersion, "calibration_id": g.CalibrationID,
		"mode": g.Mode, "decision": g.Decision, "suppression_reason": g.Reason,
		"switch_origin": g.Origin, "source": g.Source, "enforced": g.Enforced,
		"applied": g.Applied, "application_reason": g.ApplicationReason,
		"current_model": g.CurrentModel, "proposed_model": g.ProposedModel, "final_model": g.FinalModel,
		"regression_streak": g.RegressionStreak, "recovery_streak": g.RecoveryStreak, "trend": g.Trend,
		"confidence_trend": g.ConfidenceTrend, "confidence_trend_known": g.ConfidenceTrendKnown,
		"cost_trend": g.CostTrend, "cost_trend_known": g.CostTrendKnown,
		"latency_trend": g.LatencyTrend, "latency_trend_known": g.LatencyTrendKnown,
		"attributable_count": g.AttributableCount, "missing_count": g.MissingCount,
		"window_count": g.WindowCount, "cold_start": g.ColdStart,
		"switches_in_window":        g.SwitchesInWindow,
		"seconds_since_last_switch": g.SecondsSinceLastSwitch, "last_switch_known": g.LastSwitchKnown,
	}
}
