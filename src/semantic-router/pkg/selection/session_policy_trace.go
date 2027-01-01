package selection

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

	SelectorDelta          float64
	QualityGap             float64
	HandoffPenalty         float64
	PrefixCacheBenefit     float64
	PrefixCachePenalty     float64
	ToolLoopPenalty        float64
	SwitchHistoryPenalty   float64
	FrontierCostMultiplier float64
	NetSwitchAdvantage     float64

	CacheEconomics *CacheSwitchEconomics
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
			if trace.CacheEconomics != nil {
				candidate["cache_economics"] = trace.CacheEconomics.ToMap()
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
