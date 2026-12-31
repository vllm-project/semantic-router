package runtimemetrics

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

// EstimationInput describes the request-shaped context and candidate pool
// state used by Estimator to compute SR-local execution and switching cost
// estimates without contacting backend workers synchronously.
type EstimationInput struct {
	LogicalModel         string
	ServedModel          string
	PreviousModel        string
	PreviousServedModel  string
	SessionID            string
	TurnIndex            int
	ActiveToolLoop       bool
	HasNonPortableState  bool
	IdleSeconds          float64
	IdleKnown            bool
	PromptTokens         int
	ExpectedOutputTokens int
	CachedPrefixTokens   int
	CacheWarmth          float64
	CacheWarmthKnown     bool
	MaxTTFTMs            float64
	MaxTPOTMs            float64
	Pool                 *ModelPoolEvidence
	Scheduling           *Scheduling
	Feedback             *ModelFeedbackSummary
	ObservedAt           time.Time
}

// SwitchingLifecycleCost decomposes the full execution cost of switching from
// PreviousModel to LogicalModel. Cache-loss and cold-prefill latency costs are
// explicitly tagged so downstream session_aware and cache_switch_economics
// policies can prevent double-counting.
type SwitchingLifecycleCost struct {
	FromModel                   string   `json:"from_model,omitempty"`
	ToModel                     string   `json:"to_model"`
	IsSwitch                    bool     `json:"is_switch"`
	EstimatedLostCachedTokens   int      `json:"estimated_lost_cached_tokens,omitempty"`
	ColdPrefillLatencyMs        float64  `json:"cold_prefill_latency_ms"`
	QueueContentionPenaltyMs    float64  `json:"queue_contention_penalty_ms"`
	WarmStateLossScore          float64  `json:"warm_state_loss_score"`
	ContextTransferOverheadMs   float64  `json:"context_transfer_overhead_ms"`
	ExpectedTotalSwitchCostMs   float64  `json:"expected_total_switch_cost_ms"`
	NormalizedSwitchPenalty     float64  `json:"normalized_switch_penalty"`
	CacheLossAlreadyPriced      bool     `json:"cache_loss_already_priced"`
	NonCacheExecutionPenalty    float64  `json:"non_cache_execution_penalty"`
	Confidence                  float64  `json:"confidence"`
	ContributingSignals         []string `json:"contributing_signals,omitempty"`
}

// Clone returns a deep copy of SwitchingLifecycleCost.
func (s *SwitchingLifecycleCost) Clone() *SwitchingLifecycleCost {
	if s == nil {
		return nil
	}
	out := *s
	if len(s.ContributingSignals) > 0 {
		out.ContributingSignals = slices.Clone(s.ContributingSignals)
	}
	return &out
}

// CandidateExecutionEstimate is the SR-local execution estimate for one
// candidate model, combining upstream control-plane/Prometheus evidence with
// SR data-path feedback and request token geometry.
type CandidateExecutionEstimate struct {
	LogicalModel               string                  `json:"logical_model"`
	ServedModel                string                  `json:"served_model"`
	State                      SupportState            `json:"state"`
	Provenance                 FieldProvenance         `json:"provenance"`
	ExpectedQueueDelayMs       *float64                `json:"expected_queue_delay_ms,omitempty"`
	ExpectedPrefillMs          *float64                `json:"expected_prefill_ms,omitempty"`
	ExpectedDecodeMs           *float64                `json:"expected_decode_ms,omitempty"`
	ExpectedTTFTMs             *float64                `json:"expected_ttft_ms,omitempty"`
	ExpectedTPOTMs             *float64                `json:"expected_tpot_ms,omitempty"`
	ExpectedCompletionMs       *float64                `json:"expected_completion_ms,omitempty"`
	EffectivePrefixReuseRatio  *float64                `json:"effective_prefix_reuse_ratio,omitempty"`
	QueueSaturationRisk        float64                 `json:"queue_saturation_risk"`
	KVSaturationRisk           float64                 `json:"kv_saturation_risk"`
	CircuitBreakRisk           float64                 `json:"circuit_break_risk"`
	SLOViolationRisk           float64                 `json:"slo_violation_risk"`
	CompositeRiskScore         float64                 `json:"composite_risk_score"`
	Uncertainty                float64                 `json:"uncertainty"`
	Confidence                 float64                 `json:"confidence"`
	CalibrationApplied         bool                    `json:"calibration_applied"`
	CalibrationScale           float64                 `json:"calibration_scale,omitempty"`
	SwitchingCost              *SwitchingLifecycleCost `json:"switching_cost,omitempty"`
	MissingSignals             []string                `json:"missing_signals,omitempty"`
	Reason                     string                  `json:"reason,omitempty"`
}

// Clone returns a deep copy of CandidateExecutionEstimate.
func (c CandidateExecutionEstimate) Clone() CandidateExecutionEstimate {
	out := c
	out.Provenance = c.Provenance.Clone()
	out.ExpectedQueueDelayMs = cloneFloat64Ptr(c.ExpectedQueueDelayMs)
	out.ExpectedPrefillMs = cloneFloat64Ptr(c.ExpectedPrefillMs)
	out.ExpectedDecodeMs = cloneFloat64Ptr(c.ExpectedDecodeMs)
	out.ExpectedTTFTMs = cloneFloat64Ptr(c.ExpectedTTFTMs)
	out.ExpectedTPOTMs = cloneFloat64Ptr(c.ExpectedTPOTMs)
	out.ExpectedCompletionMs = cloneFloat64Ptr(c.ExpectedCompletionMs)
	out.EffectivePrefixReuseRatio = cloneFloat64Ptr(c.EffectivePrefixReuseRatio)
	out.SwitchingCost = c.SwitchingCost.Clone()
	if len(c.MissingSignals) > 0 {
		out.MissingSignals = slices.Clone(c.MissingSignals)
	}
	return out
}

// EstimatorConfig controls the local analytical execution and switch-cost models.
type EstimatorConfig struct {
	DefaultPrefillMsPerToken    float64       `json:"default_prefill_ms_per_token"`
	DefaultDecodeMsPerToken     float64       `json:"default_decode_ms_per_token"`
	DefaultBaseOverheadMs       float64       `json:"default_base_overhead_ms"`
	DefaultQueueStepMs          float64       `json:"default_queue_step_ms"`
	PDBootstrapOverheadMs       float64       `json:"pd_bootstrap_overhead_ms"`
	HighKVPenaltyThreshold      float64       `json:"high_kv_penalty_threshold"`
	CriticalKVPenaltyThreshold  float64       `json:"critical_kv_penalty_threshold"`
	HotQueueDepthThreshold      uint64        `json:"hot_queue_depth_threshold"`
	SwitchLatencyScaleMs        float64       `json:"switch_latency_scale_ms"`
	ToolLoopTransferOverheadMs  float64       `json:"tool_loop_transfer_overhead_ms"`
	MaxEvidenceAge              time.Duration `json:"max_evidence_age"`
}

// DefaultEstimatorConfig returns calibrated defaults for SR-local execution
// estimation.
func DefaultEstimatorConfig() EstimatorConfig {
	return EstimatorConfig{
		DefaultPrefillMsPerToken:   0.08,
		DefaultDecodeMsPerToken:    12.0,
		DefaultBaseOverheadMs:      25.0,
		DefaultQueueStepMs:         45.0,
		PDBootstrapOverheadMs:      18.0,
		HighKVPenaltyThreshold:     0.82,
		CriticalKVPenaltyThreshold: 0.94,
		HotQueueDepthThreshold:     4,
		SwitchLatencyScaleMs:       800.0,
		ToolLoopTransferOverheadMs: 65.0,
		MaxEvidenceAge:             5 * time.Second,
	}
}

// Estimator computes request-conditioned execution and switching estimates
// strictly from cached runtime evidence and SR data-path feedback.
type Estimator struct {
	cfg EstimatorConfig
}

// NewEstimator constructs an Estimator with normalized configuration.
func NewEstimator(cfg EstimatorConfig) *Estimator {
	defaults := DefaultEstimatorConfig()
	if cfg.DefaultPrefillMsPerToken <= 0 {
		cfg.DefaultPrefillMsPerToken = defaults.DefaultPrefillMsPerToken
	}
	if cfg.DefaultDecodeMsPerToken <= 0 {
		cfg.DefaultDecodeMsPerToken = defaults.DefaultDecodeMsPerToken
	}
	if cfg.DefaultBaseOverheadMs <= 0 {
		cfg.DefaultBaseOverheadMs = defaults.DefaultBaseOverheadMs
	}
	if cfg.DefaultQueueStepMs <= 0 {
		cfg.DefaultQueueStepMs = defaults.DefaultQueueStepMs
	}
	if cfg.PDBootstrapOverheadMs <= 0 {
		cfg.PDBootstrapOverheadMs = defaults.PDBootstrapOverheadMs
	}
	if cfg.HighKVPenaltyThreshold <= 0 || cfg.HighKVPenaltyThreshold >= 1 {
		cfg.HighKVPenaltyThreshold = defaults.HighKVPenaltyThreshold
	}
	if cfg.CriticalKVPenaltyThreshold <= cfg.HighKVPenaltyThreshold || cfg.CriticalKVPenaltyThreshold >= 1 {
		cfg.CriticalKVPenaltyThreshold = defaults.CriticalKVPenaltyThreshold
	}
	if cfg.HotQueueDepthThreshold == 0 {
		cfg.HotQueueDepthThreshold = defaults.HotQueueDepthThreshold
	}
	if cfg.SwitchLatencyScaleMs <= 0 {
		cfg.SwitchLatencyScaleMs = defaults.SwitchLatencyScaleMs
	}
	if cfg.ToolLoopTransferOverheadMs <= 0 {
		cfg.ToolLoopTransferOverheadMs = defaults.ToolLoopTransferOverheadMs
	}
	if cfg.MaxEvidenceAge <= 0 {
		cfg.MaxEvidenceAge = defaults.MaxEvidenceAge
	}
	return &Estimator{cfg: cfg}
}

// Estimate computes a CandidateExecutionEstimate for one candidate model.
func (e *Estimator) Estimate(in EstimationInput) CandidateExecutionEstimate {
	if e == nil {
		e = NewEstimator(DefaultEstimatorConfig())
	}
	now := in.ObservedAt
	if now.IsZero() {
		now = time.Now()
	}
	served := strings.TrimSpace(in.ServedModel)
	if served == "" {
		served = strings.TrimSpace(in.LogicalModel)
	}

	out := CandidateExecutionEstimate{
		LogicalModel: in.LogicalModel,
		ServedModel:  served,
		State:        SupportAvailable,
		Uncertainty:  0.45,
		Confidence:   0.55,
		Provenance: FieldProvenance{
			Source:     ProvenanceSRLocalEstimate,
			State:      SupportAvailable,
			ObservedAt: &now,
		},
	}

	if in.Pool == nil && in.Feedback == nil && in.Scheduling == nil {
		out.State = SupportUnavailable
		out.Provenance.State = SupportUnavailable
		out.Provenance.Reason = "no_runtime_or_feedback_evidence"
		out.Reason = "no_runtime_or_feedback_evidence"
		out.Uncertainty = 1.0
		out.Confidence = 0.0
		out.MissingSignals = []string{"pool_evidence", "feedback_summary", "scheduling_diagnostics"}
		return out
	}

	var missing []string
	prefillSlope := e.cfg.DefaultPrefillMsPerToken
	decodeSlope := e.cfg.DefaultDecodeMsPerToken
	baseOverhead := e.cfg.DefaultBaseOverheadMs

	if in.Feedback != nil && in.Feedback.TotalRequests > 0 {
		prefillSlope = in.Feedback.PrefillMsPerToken
		decodeSlope = in.Feedback.DecodeMsPerToken
		baseOverhead = in.Feedback.BaseOverheadMs
	} else {
		missing = append(missing, "feedback_summary")
	}

	isSwitch := strings.TrimSpace(in.PreviousModel) != "" &&
		strings.TrimSpace(in.PreviousModel) != strings.TrimSpace(in.LogicalModel)

	// 1. Estimate effective prefix reuse ratio without fabricating per-request
	// cache residency from aggregate pool counters. Pool-wide cache hit ratio
	// acts only as a conservative prior when session continuity exists or when
	// warm shared prefixes exist; on a model switch without target model warmth,
	// request-specific prefix reuse drops toward the pool baseline * 0.15.
	effectiveReuse := e.estimatePrefixReuseRatio(in, isSwitch, &missing)
	out.EffectivePrefixReuseRatio = &effectiveReuse

	// 2. Estimate queue delay and queue saturation risk.
	queueDelayMs, queueRisk := e.estimateQueueDelayAndRisk(in, &missing)
	out.ExpectedQueueDelayMs = &queueDelayMs
	out.QueueSaturationRisk = queueRisk

	// 3. Estimate KV cache pressure and circuit breaker risk.
	kvRisk := e.estimateKVSaturationRisk(in, &missing)
	out.KVSaturationRisk = kvRisk
	circuitRisk := e.estimateCircuitBreakRisk(in)
	out.CircuitBreakRisk = circuitRisk

	// 4. Estimate prefill, decode, TTFT, TPOT, and completion time.
	promptTokens := math.Max(float64(in.PromptTokens), 32.0)
	outputTokens := math.Max(float64(in.ExpectedOutputTokens), 64.0)
	uncachedPromptTokens := promptTokens * (1.0 - clampFloat(effectiveReuse, 0, 0.95))

	// KV contention inflates prefill latency nonlinearly above high threshold.
	kvMultiplier := 1.0
	if kvRisk > 0.5 {
		kvMultiplier += (kvRisk - 0.5) * 1.4
	}
	prefillMs := baseOverhead + uncachedPromptTokens*prefillSlope*kvMultiplier
	if in.Pool != nil && in.Pool.Disaggregated != nil && in.Pool.Disaggregated.Enabled {
		bootstrap := e.cfg.PDBootstrapOverheadMs
		if in.Pool.Disaggregated.BootstrapOverheadMs != nil && *in.Pool.Disaggregated.BootstrapOverheadMs > 0 {
			bootstrap = *in.Pool.Disaggregated.BootstrapOverheadMs
		}
		prefillMs += bootstrap
		if in.Pool.Disaggregated.KVTransferLatencyMs != nil && *in.Pool.Disaggregated.KVTransferLatencyMs > 0 {
			prefillMs += *in.Pool.Disaggregated.KVTransferLatencyMs
		}
	}

	rawTTFTMs := queueDelayMs + prefillMs
	// Blend with upstream Prometheus / feedback EWMA when available.
	rawTTFTMs = e.blendObservedTTFT(in, rawTTFTMs, isSwitch)

	tpotMs := e.blendObservedTPOT(in, decodeSlope*(1.0+0.35*kvRisk))
	decodeMs := outputTokens * tpotMs
	rawCompletionMs := rawTTFTMs + decodeMs

	// Apply online residual calibration if feedback has sufficient samples.
	ttftMs := rawTTFTMs
	completionMs := rawCompletionMs
	out.CalibrationScale = 1.0
	if in.Feedback != nil && in.Feedback.TTFTResidual.Samples > 0 {
		scale := in.Feedback.TTFTResidual.ScaleCorrection
		offset := in.Feedback.TTFTResidual.AdditiveOffsetMs
		if scale != 1.0 || offset != 0.0 {
			ttftMs = math.Max(rawTTFTMs*scale+offset, 1.0)
			out.CalibrationApplied = true
			out.CalibrationScale = scale
		}
	}
	if in.Feedback != nil && in.Feedback.CompletionResidual.Samples > 0 {
		scale := in.Feedback.CompletionResidual.ScaleCorrection
		offset := in.Feedback.CompletionResidual.AdditiveOffsetMs
		if scale != 1.0 || offset != 0.0 {
			completionMs = math.Max(ttftMs+decodeMs*scale+offset, ttftMs+1.0)
			out.CalibrationApplied = true
		}
	} else {
		completionMs = ttftMs + decodeMs
	}

	out.ExpectedPrefillMs = &prefillMs
	out.ExpectedDecodeMs = &decodeMs
	out.ExpectedTTFTMs = &ttftMs
	out.ExpectedTPOTMs = &tpotMs
	out.ExpectedCompletionMs = &completionMs

	// 5. Compute SLO violation risk and composite risk score.
	sloRisk := e.computeSLORisk(in, ttftMs, tpotMs, queueRisk, kvRisk, circuitRisk)
	out.SLOViolationRisk = sloRisk
	out.CompositeRiskScore = clampFloat(
		0.35*sloRisk+0.25*queueRisk+0.25*kvRisk+0.15*circuitRisk,
		0.0,
		1.0,
	)

	// 6. Compute uncertainty and confidence from surface freshness and residual dispersion.
	uncertainty := e.computeUncertainty(in, missing)
	out.Uncertainty = uncertainty
	out.Confidence = clampFloat(1.0-uncertainty, 0.05, 0.99)
	out.Provenance.Confidence = cloneFloat64Ptr(&out.Confidence)
	out.MissingSignals = missing

	// 7. Compute full switching lifecycle cost when session context has a previous model.
	if strings.TrimSpace(in.PreviousModel) != "" {
		switchCost := e.estimateSwitchingCost(in, isSwitch, prefillSlope, queueDelayMs, kvMultiplier, out.Confidence)
		out.SwitchingCost = &switchCost
	}

	return out
}

func (e *Estimator) estimatePrefixReuseRatio(in EstimationInput, isSwitch bool, missing *[]string) float64 {
	// If request-specific cache warmth is known for the current session owner:
	if !isSwitch && in.CacheWarmthKnown && in.CacheWarmth > 0 {
		warmth := clampFloat(in.CacheWarmth, 0, 0.95)
		if in.Pool != nil && in.Pool.PoolPrefixCacheHitRate != nil {
			return clampFloat(0.75*warmth+0.25*(*in.Pool.PoolPrefixCacheHitRate), 0, 0.95)
		}
		return warmth
	}
	if !isSwitch && in.CachedPrefixTokens > 0 && in.PromptTokens > 0 {
		return clampFloat(float64(in.CachedPrefixTokens)/float64(in.PromptTokens), 0, 0.95)
	}
	if isSwitch {
		if in.Feedback != nil && in.Feedback.ObservedSwitchCacheRatio != nil {
			return clampFloat(*in.Feedback.ObservedSwitchCacheRatio, 0, 0.90)
		}
		if in.Pool != nil && in.Pool.PoolPrefixCacheHitRate != nil {
			// A switch to a different model pool cannot claim the previous model's
			// session prefix, only shared system prompt prefixes reflected at low weight.
			return clampFloat(*in.Pool.PoolPrefixCacheHitRate*0.15, 0, 0.35)
		}
		return 0.0
	}
	if in.Feedback != nil && in.Feedback.ObservedStayCacheRatio != nil {
		return clampFloat(*in.Feedback.ObservedStayCacheRatio, 0, 0.92)
	}
	if in.Pool != nil && in.Pool.PoolPrefixCacheHitRate != nil {
		// Pool-wide hit rate is an aggregate prior, discounted because it is not
		// request-conditioned residency.
		return clampFloat(*in.Pool.PoolPrefixCacheHitRate*0.60, 0, 0.85)
	}
	*missing = append(*missing, "prefix_cache_ratio")
	return 0.0
}

func (e *Estimator) estimateQueueDelayAndRisk(in EstimationInput, missing *[]string) (float64, float64) {
	var queueDelayMs float64
	var queueRisk float64
	var observedQueue bool

	if in.Pool != nil {
		if in.Pool.RouterMetrics != nil && in.Pool.RouterMetrics.QueueWaitSeconds != nil && in.Pool.RouterMetrics.QueueWaitSeconds.P95 != nil {
			queueDelayMs = *in.Pool.RouterMetrics.QueueWaitSeconds.P95 * 1000.0
			observedQueue = true
		}
		if qDepth, _, ok := in.Pool.EffectiveQueueDepth(); ok {
			observedQueue = true
			replicas := math.Max(float64(in.Pool.HealthyRegularWorkers), 1.0)
			if in.Pool.Disaggregated != nil && in.Pool.Disaggregated.Prefill != nil && in.Pool.Disaggregated.Prefill.HealthyWorkers > 0 {
				replicas = float64(in.Pool.Disaggregated.Prefill.HealthyWorkers)
			}
			perReplicaQueue := float64(qDepth) / replicas
			depthDelay := perReplicaQueue * e.cfg.DefaultQueueStepMs
			if depthDelay > queueDelayMs {
				queueDelayMs = depthDelay
			}
			hotThreshold := float64(e.cfg.HotQueueDepthThreshold)
			queueRisk = clampFloat(perReplicaQueue/(hotThreshold*1.5), 0.0, 1.0)
		} else if in.Pool.HealthyRegularWorkers > 0 && in.Pool.AverageRegularLoad > 0 {
			observedQueue = true
			loadExcess := math.Max(in.Pool.AverageRegularLoad-2.0, 0.0)
			queueDelayMs = math.Max(queueDelayMs, loadExcess*e.cfg.DefaultQueueStepMs*0.5)
			queueRisk = clampFloat(in.Pool.AverageRegularLoad/16.0, 0.0, 1.0)
		}
	}

	if in.Scheduling != nil && in.Scheduling.Status == "available" {
		for _, rank := range in.Scheduling.Ranks {
			if rank.ObservationFresh != nil && *rank.ObservationFresh && rank.Rolling.RouterQueueSeconds != nil {
				schedQueueMs := *rank.Rolling.RouterQueueSeconds * 1000.0
				if schedQueueMs > queueDelayMs {
					queueDelayMs = schedQueueMs
				}
				observedQueue = true
			}
		}
	}

	if !observedQueue {
		*missing = append(*missing, "queue_depth")
	}
	return queueDelayMs, queueRisk
}

func (e *Estimator) estimateKVSaturationRisk(in EstimationInput, missing *[]string) float64 {
	var worstKV float64
	var found bool

	if in.Pool != nil {
		if kv, _, ok := in.Pool.EffectiveKVUsage(); ok {
			worstKV = kv
			found = true
		}
	}
	if in.Scheduling != nil && in.Scheduling.Status == "available" {
		for _, rank := range in.Scheduling.Ranks {
			if rank.ObservationFresh != nil && *rank.ObservationFresh && rank.KVUsageRatio != nil {
				if !found || *rank.KVUsageRatio > worstKV {
					worstKV = *rank.KVUsageRatio
					found = true
				}
			}
		}
	}
	if !found {
		*missing = append(*missing, "kv_cache_usage")
		return 0.0
	}
	if worstKV <= 0.50 {
		return worstKV * 0.25
	}
	if worstKV < e.cfg.HighKVPenaltyThreshold {
		span := e.cfg.HighKVPenaltyThreshold - 0.50
		return 0.125 + 0.375*((worstKV-0.50)/math.Max(span, 0.05))
	}
	if worstKV < e.cfg.CriticalKVPenaltyThreshold {
		span := e.cfg.CriticalKVPenaltyThreshold - e.cfg.HighKVPenaltyThreshold
		return 0.50 + 0.35*((worstKV-e.cfg.HighKVPenaltyThreshold)/math.Max(span, 0.02))
	}
	return clampFloat(0.85+0.15*((worstKV-e.cfg.CriticalKVPenaltyThreshold)/math.Max(1.0-e.cfg.CriticalKVPenaltyThreshold, 0.01)), 0.85, 1.0)
}

func (e *Estimator) estimateCircuitBreakRisk(in EstimationInput) float64 {
	var risk float64
	if in.Pool != nil {
		if !in.Pool.IsServingCapable() {
			return 1.0
		}
		if in.Pool.TotalWorkers > 0 {
			openFraction := float64(in.Pool.OpenCircuitWorkers) / float64(in.Pool.TotalWorkers)
			halfOpenFraction := float64(in.Pool.HalfOpenCircuitWorkers) / float64(in.Pool.TotalWorkers)
			drainingFraction := float64(in.Pool.DrainingWorkers) / float64(in.Pool.TotalWorkers)
			risk = clampFloat(0.75*openFraction+0.40*halfOpenFraction+0.30*drainingFraction, 0, 1)
		}
		if in.Pool.RouterMetrics != nil {
			if in.Pool.RouterMetrics.FailureRate != nil && in.Pool.RouterMetrics.RequestRate != nil && *in.Pool.RouterMetrics.RequestRate > 0 {
				failRatio := clampFloat(*in.Pool.RouterMetrics.FailureRate/(*in.Pool.RouterMetrics.RequestRate), 0, 1)
				if failRatio > risk {
					risk = failRatio
				}
			}
		}
	}
	if in.Feedback != nil && in.Feedback.TotalRequests >= 3 {
		fbRisk := clampFloat(in.Feedback.FailureRate+0.5*in.Feedback.TimeoutRate, 0, 1)
		risk = math.Max(risk, fbRisk)
	}
	return risk
}

func (e *Estimator) blendObservedTTFT(in EstimationInput, analyticalMs float64, isSwitch bool) float64 {
	var observed []float64
	var weights []float64

	observed = append(observed, analyticalMs)
	weights = append(weights, 0.45)

	if in.Pool != nil && in.Pool.RouterMetrics != nil && in.Pool.RouterMetrics.TTFTSeconds != nil {
		if in.Pool.RouterMetrics.TTFTSeconds.P95 != nil && *in.Pool.RouterMetrics.TTFTSeconds.P95 > 0 {
			observed = append(observed, *in.Pool.RouterMetrics.TTFTSeconds.P95*1000.0)
			weights = append(weights, 0.30)
		} else if in.Pool.RouterMetrics.TTFTSeconds.Mean != nil && *in.Pool.RouterMetrics.TTFTSeconds.Mean > 0 {
			observed = append(observed, *in.Pool.RouterMetrics.TTFTSeconds.Mean*1000.0)
			weights = append(weights, 0.25)
		}
	}
	if in.Feedback != nil {
		if isSwitch && in.Feedback.SwitchEWMA_TTFTMs != nil && *in.Feedback.SwitchEWMA_TTFTMs > 0 {
			observed = append(observed, *in.Feedback.SwitchEWMA_TTFTMs)
			weights = append(weights, 0.35)
		} else if !isSwitch && in.Feedback.StayEWMA_TTFTMs != nil && *in.Feedback.StayEWMA_TTFTMs > 0 {
			observed = append(observed, *in.Feedback.StayEWMA_TTFTMs)
			weights = append(weights, 0.35)
		} else if in.Feedback.EWMA_TTFTMs != nil && *in.Feedback.EWMA_TTFTMs > 0 {
			observed = append(observed, *in.Feedback.EWMA_TTFTMs)
			weights = append(weights, 0.25)
		}
	}

	var weightedSum, totalWeight float64
	for i, val := range observed {
		weightedSum += val * weights[i]
		totalWeight += weights[i]
	}
	if totalWeight <= 0 {
		return analyticalMs
	}
	return weightedSum / totalWeight
}

func (e *Estimator) blendObservedTPOT(in EstimationInput, analyticalMs float64) float64 {
	var observed []float64
	var weights []float64

	observed = append(observed, analyticalMs)
	weights = append(weights, 0.45)

	if in.Pool != nil && in.Pool.RouterMetrics != nil && in.Pool.RouterMetrics.TPOTSeconds != nil {
		if in.Pool.RouterMetrics.TPOTSeconds.P95 != nil && *in.Pool.RouterMetrics.TPOTSeconds.P95 > 0 {
			observed = append(observed, *in.Pool.RouterMetrics.TPOTSeconds.P95*1000.0)
			weights = append(weights, 0.30)
		} else if in.Pool.RouterMetrics.TPOTSeconds.Mean != nil && *in.Pool.RouterMetrics.TPOTSeconds.Mean > 0 {
			observed = append(observed, *in.Pool.RouterMetrics.TPOTSeconds.Mean*1000.0)
			weights = append(weights, 0.25)
		}
	}
	if in.Feedback != nil && in.Feedback.EWMA_TPOTMs != nil && *in.Feedback.EWMA_TPOTMs > 0 {
		observed = append(observed, *in.Feedback.EWMA_TPOTMs)
		weights = append(weights, 0.35)
	}

	var weightedSum, totalWeight float64
	for i, val := range observed {
		weightedSum += val * weights[i]
		totalWeight += weights[i]
	}
	if totalWeight <= 0 {
		return analyticalMs
	}
	return weightedSum / totalWeight
}

func (e *Estimator) computeSLORisk(in EstimationInput, ttftMs, tpotMs, queueRisk, kvRisk, circuitRisk float64) float64 {
	var ttftRisk, tpotRisk float64
	if in.MaxTTFTMs > 0 {
		ratio := ttftMs / in.MaxTTFTMs
		if ratio >= 1.0 {
			ttftRisk = clampFloat(0.75+0.25*(ratio-1.0), 0.75, 1.0)
		} else if ratio > 0.70 {
			ttftRisk = 0.75 * ((ratio - 0.70) / 0.30)
		}
	}
	if in.MaxTPOTMs > 0 {
		ratio := tpotMs / in.MaxTPOTMs
		if ratio >= 1.0 {
			tpotRisk = clampFloat(0.75+0.25*(ratio-1.0), 0.75, 1.0)
		} else if ratio > 0.70 {
			tpotRisk = 0.75 * ((ratio - 0.70) / 0.30)
		}
	}
	explicitSLORisk := math.Max(ttftRisk, tpotRisk)
	implicitTailRisk := clampFloat(0.45*queueRisk+0.35*kvRisk+0.20*circuitRisk, 0, 1)
	if in.MaxTTFTMs > 0 || in.MaxTPOTMs > 0 {
		return clampFloat(math.Max(explicitSLORisk, 0.6*explicitSLORisk+0.4*implicitTailRisk), 0, 1)
	}
	return implicitTailRisk
}

func (e *Estimator) computeUncertainty(in EstimationInput, missing []string) float64 {
	baseUncertainty := 0.15 + 0.12*float64(len(missing))
	if in.Pool != nil {
		for _, prov := range in.Pool.SurfaceProvenance {
			switch prov.State {
			case SupportStale:
				baseUncertainty += 0.18
			case SupportUnavailable, SupportInvalid:
				baseUncertainty += 0.12
			}
		}
	} else {
		baseUncertainty += 0.25
	}
	if in.Feedback != nil && in.Feedback.TTFTResidual.Samples > 0 {
		baseUncertainty = 0.55*baseUncertainty + 0.45*in.Feedback.TTFTResidual.UncertaintyScore
	}
	return clampFloat(baseUncertainty, 0.05, 0.95)
}

func (e *Estimator) estimateSwitchingCost(
	in EstimationInput,
	isSwitch bool,
	prefillSlope float64,
	queueDelayMs float64,
	kvMultiplier float64,
	confidence float64,
) SwitchingLifecycleCost {
	cost := SwitchingLifecycleCost{
		FromModel:  in.PreviousModel,
		ToModel:    in.LogicalModel,
		IsSwitch:   isSwitch,
		Confidence: confidence,
	}
	if !isSwitch {
		return cost
	}

	var signals []string
	// Estimate lost cached prefix tokens when moving off the current model.
	lostTokens := in.CachedPrefixTokens
	if lostTokens <= 0 && in.PromptTokens > 0 && in.CacheWarmthKnown && in.CacheWarmth > 0 {
		lostTokens = int(math.Round(float64(in.PromptTokens) * clampFloat(in.CacheWarmth, 0, 0.95)))
		signals = append(signals, "session_cache_warmth")
	} else if lostTokens > 0 {
		signals = append(signals, "session_cached_prefix_tokens")
	}
	cost.EstimatedLostCachedTokens = lostTokens

	// 1. Cold prefill latency penalty on the target model for the lost prefix.
	coldPrefillMs := float64(lostTokens) * prefillSlope * kvMultiplier
	if in.Feedback != nil && in.Feedback.ObservedSwitchPenaltyMs != nil && *in.Feedback.ObservedSwitchPenaltyMs > 0 {
		coldPrefillMs = 0.5*coldPrefillMs + 0.5*(*in.Feedback.ObservedSwitchPenaltyMs)
		signals = append(signals, "feedback_observed_switch_penalty")
	}
	if in.Feedback != nil && in.Feedback.SwitchCostResidual.Samples > 0 {
		coldPrefillMs = math.Max(
			coldPrefillMs*in.Feedback.SwitchCostResidual.ScaleCorrection+in.Feedback.SwitchCostResidual.AdditiveOffsetMs,
			0,
		)
		signals = append(signals, "feedback_switch_residual_calibration")
	}
	cost.ColdPrefillLatencyMs = coldPrefillMs

	// 2. Queue contention penalty on the target pool at switch time.
	cost.QueueContentionPenaltyMs = queueDelayMs
	if queueDelayMs > 0 {
		signals = append(signals, "target_queue_contention")
	}

	// 3. Context transfer & tool-loop state re-materialization overhead.
	var transferMs float64
	if in.ActiveToolLoop {
		transferMs += e.cfg.ToolLoopTransferOverheadMs
		signals = append(signals, "active_tool_loop_handoff")
	}
	if in.TurnIndex > 1 {
		transferMs += math.Min(float64(in.TurnIndex)*6.0, 60.0)
	}
	if in.Pool != nil && in.Pool.Disaggregated != nil && in.Pool.Disaggregated.Enabled {
		transferMs += e.cfg.PDBootstrapOverheadMs
		signals = append(signals, "pd_disaggregated_bootstrap")
	}
	cost.ContextTransferOverheadMs = transferMs

	// 4. Warm state loss score in [0, 1].
	warmLoss := 0.0
	if in.PromptTokens > 0 && lostTokens > 0 {
		warmLoss = clampFloat(float64(lostTokens)/float64(in.PromptTokens), 0, 1)
	} else if in.CacheWarmthKnown {
		warmLoss = clampFloat(in.CacheWarmth, 0, 1)
	}
	if in.IdleKnown && in.IdleSeconds > 300 {
		decay := math.Exp(-(in.IdleSeconds - 300) / 300.0)
		warmLoss *= decay
	}
	cost.WarmStateLossScore = warmLoss

	totalMs := coldPrefillMs + queueDelayMs + transferMs
	cost.ExpectedTotalSwitchCostMs = totalMs

	scale := math.Max(e.cfg.SwitchLatencyScaleMs, 100.0)
	cost.NormalizedSwitchPenalty = clampFloat(totalMs/scale, 0.0, 1.0)
	// NonCacheExecutionPenalty isolates queue contention and context-transfer
	// overhead from cache-loss prefill penalty so session_aware and
	// cache_switch_economics never double-count cache rewrite cost.
	cost.NonCacheExecutionPenalty = clampFloat((queueDelayMs+transferMs)/scale, 0.0, 1.0)
	cost.ContributingSignals = signals

	return cost
}

// ValidateEstimate verifies that all populated fields on a CandidateExecutionEstimate
// are finite and non-negative.
func ValidateEstimate(est CandidateExecutionEstimate) error {
	if strings.TrimSpace(est.LogicalModel) == "" && strings.TrimSpace(est.ServedModel) == "" {
		return fmt.Errorf("candidate execution estimate requires model identifier")
	}
	for _, ptr := range []*float64{
		est.ExpectedQueueDelayMs,
		est.ExpectedPrefillMs,
		est.ExpectedDecodeMs,
		est.ExpectedTTFTMs,
		est.ExpectedTPOTMs,
		est.ExpectedCompletionMs,
	} {
		if ptr != nil && (*ptr < 0 || math.IsNaN(*ptr) || math.IsInf(*ptr, 0)) {
			return fmt.Errorf("invalid negative or non-finite latency in estimate for %q", est.LogicalModel)
		}
	}
	if est.EffectivePrefixReuseRatio != nil && !validRatioValue(*est.EffectivePrefixReuseRatio) {
		return fmt.Errorf("invalid effective_prefix_reuse_ratio in estimate for %q", est.LogicalModel)
	}
	for _, ratio := range []float64{
		est.QueueSaturationRisk,
		est.KVSaturationRisk,
		est.CircuitBreakRisk,
		est.SLOViolationRisk,
		est.CompositeRiskScore,
		est.Uncertainty,
		est.Confidence,
	} {
		if !validRatioValue(ratio) {
			return fmt.Errorf("invalid risk or confidence ratio in estimate for %q", est.LogicalModel)
		}
	}
	return nil
}
