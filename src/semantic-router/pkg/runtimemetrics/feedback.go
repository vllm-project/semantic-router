package runtimemetrics

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"
	"time"
)

// FeedbackEvent is one request-level execution outcome observed on SR's data
// path and linked back to the evidence snapshot used at routing time.
type FeedbackEvent struct {
	RequestID                  string     `json:"request_id,omitempty"`
	SessionID                  string     `json:"session_id,omitempty"`
	DecisionName               string     `json:"decision_name,omitempty"`
	LogicalModel               string     `json:"logical_model"`
	ServedModel                string     `json:"served_model"`
	PreviousModel              string     `json:"previous_model,omitempty"`
	Switched                   bool       `json:"switched,omitempty"`
	Streaming                  bool       `json:"streaming,omitempty"`
	PromptTokens               int        `json:"prompt_tokens,omitempty"`
	CachedPromptTokens         int        `json:"cached_prompt_tokens,omitempty"`
	CachedPromptTokensReported bool       `json:"cached_prompt_tokens_reported,omitempty"`
	CompletionTokens           int        `json:"completion_tokens,omitempty"`
	TTFTSeconds                *float64   `json:"ttft_seconds,omitempty"`
	TPOTSeconds                *float64   `json:"tpot_seconds,omitempty"`
	E2ESeconds                 *float64   `json:"e2e_seconds,omitempty"`
	PredictedTTFTMs            *float64   `json:"predicted_ttft_ms,omitempty"`
	PredictedCompletionMs      *float64   `json:"predicted_completion_ms,omitempty"`
	PredictedSwitchCostMs      *float64   `json:"predicted_switch_cost_ms,omitempty"`
	StatusCode                 int        `json:"status_code,omitempty"`
	Succeeded                  bool       `json:"succeeded"`
	Timeout                    bool       `json:"timeout,omitempty"`
	Cancelled                  bool       `json:"cancelled,omitempty"`
	FallbackTriggered          bool       `json:"fallback_triggered,omitempty"`
	RetryCount                 int        `json:"retry_count,omitempty"`
	EvidenceObservedAt         *time.Time `json:"evidence_observed_at,omitempty"`
	EvidenceAgeSeconds         *float64   `json:"evidence_age_seconds,omitempty"`
	CompletedAt                time.Time  `json:"completed_at"`
}

// ResidualSummary captures prediction-vs-realized error statistics for one
// latency or switch dimension on a served model pool.
type ResidualSummary struct {
	Samples             uint64  `json:"samples"`
	MeanAbsoluteErrorMs float64 `json:"mean_absolute_error_ms"`
	RootMeanSquareErrMs float64 `json:"root_mean_square_error_ms"`
	MeanSignedBiasMs    float64 `json:"mean_signed_bias_ms"`
	ScaleCorrection     float64 `json:"scale_correction"`
	AdditiveOffsetMs    float64 `json:"additive_offset_ms"`
	UncertaintyScore    float64 `json:"uncertainty_score"`
}

// Clone returns a deep copy of ResidualSummary.
func (r ResidualSummary) Clone() ResidualSummary {
	return r
}

// ModelFeedbackSummary aggregates SR data-path execution observations and
// calibration parameters for one served model.
type ModelFeedbackSummary struct {
	ServedModel               string           `json:"served_model"`
	LogicalModels             []string         `json:"logical_models,omitempty"`
	TotalRequests             uint64           `json:"total_requests"`
	SuccessfulRequests        uint64           `json:"successful_requests"`
	FailedRequests            uint64           `json:"failed_requests"`
	TimeoutRequests           uint64           `json:"timeout_requests"`
	FallbackRequests          uint64           `json:"fallback_requests"`
	SwitchRequests            uint64           `json:"switch_requests"`
	StayRequests              uint64           `json:"stay_requests"`
	SuccessRate               float64          `json:"success_rate"`
	FailureRate               float64          `json:"failure_rate"`
	TimeoutRate               float64          `json:"timeout_rate"`
	FallbackRate              float64          `json:"fallback_rate"`
	EWMA_TTFTMs               *float64         `json:"ewma_ttft_ms,omitempty"`
	EWMA_TPOTMs               *float64         `json:"ewma_tpot_ms,omitempty"`
	EWMA_E2EMs                *float64         `json:"ewma_e2e_ms,omitempty"`
	SwitchEWMA_TTFTMs         *float64         `json:"switch_ewma_ttft_ms,omitempty"`
	StayEWMA_TTFTMs           *float64         `json:"stay_ewma_ttft_ms,omitempty"`
	ObservedSwitchPenaltyMs   *float64         `json:"observed_switch_penalty_ms,omitempty"`
	ObservedCacheHitRatio     *float64         `json:"observed_cache_hit_ratio,omitempty"`
	ObservedSwitchCacheRatio  *float64         `json:"observed_switch_cache_ratio,omitempty"`
	ObservedStayCacheRatio    *float64         `json:"observed_stay_cache_ratio,omitempty"`
	CacheReportedSamples      uint64           `json:"cache_reported_samples"`
	TTFTQuantilesMs           *HistogramSummary `json:"ttft_quantiles_ms,omitempty"`
	E2EQuantilesMs            *HistogramSummary `json:"e2e_quantiles_ms,omitempty"`
	TTFTResidual              ResidualSummary  `json:"ttft_residual"`
	CompletionResidual        ResidualSummary  `json:"completion_residual"`
	SwitchCostResidual        ResidualSummary  `json:"switch_cost_residual"`
	PrefillMsPerToken         float64          `json:"calibrated_prefill_ms_per_token"`
	DecodeMsPerToken          float64          `json:"calibrated_decode_ms_per_token"`
	BaseOverheadMs            float64          `json:"calibrated_base_overhead_ms"`
	LastObservedAt            *time.Time       `json:"last_observed_at,omitempty"`
}

// Clone returns a deep copy of ModelFeedbackSummary.
func (m ModelFeedbackSummary) Clone() ModelFeedbackSummary {
	out := m
	if len(m.LogicalModels) > 0 {
		out.LogicalModels = slices.Clone(m.LogicalModels)
	}
	out.EWMA_TTFTMs = cloneFloat64Ptr(m.EWMA_TTFTMs)
	out.EWMA_TPOTMs = cloneFloat64Ptr(m.EWMA_TPOTMs)
	out.EWMA_E2EMs = cloneFloat64Ptr(m.EWMA_E2EMs)
	out.SwitchEWMA_TTFTMs = cloneFloat64Ptr(m.SwitchEWMA_TTFTMs)
	out.StayEWMA_TTFTMs = cloneFloat64Ptr(m.StayEWMA_TTFTMs)
	out.ObservedSwitchPenaltyMs = cloneFloat64Ptr(m.ObservedSwitchPenaltyMs)
	out.ObservedCacheHitRatio = cloneFloat64Ptr(m.ObservedCacheHitRatio)
	out.ObservedSwitchCacheRatio = cloneFloat64Ptr(m.ObservedSwitchCacheRatio)
	out.ObservedStayCacheRatio = cloneFloat64Ptr(m.ObservedStayCacheRatio)
	out.TTFTQuantilesMs = m.TTFTQuantilesMs.Clone()
	out.E2EQuantilesMs = m.E2EQuantilesMs.Clone()
	if m.LastObservedAt != nil {
		t := *m.LastObservedAt
		out.LastObservedAt = &t
	}
	return out
}

// FeedbackConfig configures bounded rolling windows and EWMA decay for
// FeedbackObserver.
type FeedbackConfig struct {
	Enabled          bool          `json:"enabled"`
	WindowSize       int           `json:"window_size"`
	EWMAAlpha        float64       `json:"ewma_alpha"`
	MaxSampleAge     time.Duration `json:"max_sample_age"`
	MinCalibSamples  int           `json:"min_calibration_samples"`
	DefaultPrefillMs float64       `json:"default_prefill_ms_per_token"`
	DefaultDecodeMs  float64       `json:"default_decode_ms_per_token"`
	DefaultBaseMs    float64       `json:"default_base_overhead_ms"`
}

// DefaultFeedbackConfig returns production-safe defaults for SR-local execution
// feedback observation and online calibration.
func DefaultFeedbackConfig() FeedbackConfig {
	return FeedbackConfig{
		Enabled:          true,
		WindowSize:       256,
		EWMAAlpha:        0.15,
		MaxSampleAge:     15 * time.Minute,
		MinCalibSamples:  5,
		DefaultPrefillMs: 0.08,
		DefaultDecodeMs:  12.0,
		DefaultBaseMs:    25.0,
	}
}

type timedFloatSample struct {
	value float64
	at    time.Time
}

type residualAccumulator struct {
	samples uint64
	ewmaAbs float64
	ewmaSq  float64
	ewmaErr float64
	ewmaRel float64
}

func (r *residualAccumulator) observe(predictedMs, actualMs, alpha float64) {
	if math.IsNaN(predictedMs) || math.IsNaN(actualMs) || predictedMs < 0 || actualMs < 0 {
		return
	}
	errMs := actualMs - predictedMs
	absErr := math.Abs(errMs)
	sqErr := errMs * errMs
	rel := 1.0
	if predictedMs > 1.0 {
		rel = clampFloat(actualMs/predictedMs, 0.25, 4.0)
	}
	r.samples++
	if r.samples == 1 {
		r.ewmaAbs = absErr
		r.ewmaSq = sqErr
		r.ewmaErr = errMs
		r.ewmaRel = rel
		return
	}
	r.ewmaAbs = alpha*absErr + (1-alpha)*r.ewmaAbs
	r.ewmaSq = alpha*sqErr + (1-alpha)*r.ewmaSq
	r.ewmaErr = alpha*errMs + (1-alpha)*r.ewmaErr
	r.ewmaRel = alpha*rel + (1-alpha)*r.ewmaRel
}

func (r residualAccumulator) summary(minSamples int) ResidualSummary {
	if r.samples == 0 {
		return ResidualSummary{
			ScaleCorrection:  1.0,
			UncertaintyScore: 0.5,
		}
	}
	rmse := math.Sqrt(math.Max(r.ewmaSq, 0))
	scale := 1.0
	offset := 0.0
	if int(r.samples) >= minSamples {
		scale = clampFloat(r.ewmaRel, 0.4, 2.5)
		offset = clampFloat(r.ewmaErr*0.5, -500.0, 2000.0)
	}
	// Uncertainty shrinks with sample support and grows with relative residual dispersion.
	sampleFactor := 1.0 / math.Sqrt(float64(r.samples)+1.0)
	relDispersion := clampFloat(r.ewmaAbs/math.Max(rmse+50.0, 50.0), 0.0, 1.0)
	uncertainty := clampFloat(0.55*sampleFactor+0.45*relDispersion, 0.05, 0.95)
	return ResidualSummary{
		Samples:             r.samples,
		MeanAbsoluteErrorMs: r.ewmaAbs,
		RootMeanSquareErrMs: rmse,
		MeanSignedBiasMs:    r.ewmaErr,
		ScaleCorrection:     scale,
		AdditiveOffsetMs:    offset,
		UncertaintyScore:    uncertainty,
	}
}

type modelFeedbackState struct {
	servedModel        string
	logicalModels      map[string]struct{}
	totalRequests      uint64
	successfulRequests uint64
	failedRequests     uint64
	timeoutRequests    uint64
	fallbackRequests   uint64
	switchRequests     uint64
	stayRequests       uint64

	ewmaTTFTMs       *float64
	ewmaTPOTMs       *float64
	ewmaE2EMs        *float64
	switchEWMATTFTMs *float64
	stayEWMATTFTMs   *float64

	cacheSamples       uint64
	ewmaCacheRatio     *float64
	switchCacheSamples uint64
	ewmaSwitchCache    *float64
	stayCacheSamples   uint64
	ewmaStayCache      *float64

	ttftWindow []timedFloatSample
	e2eWindow  []timedFloatSample

	ttftResidual       residualAccumulator
	completionResidual residualAccumulator
	switchResidual     residualAccumulator

	prefillMsPerToken float64
	decodeMsPerToken  float64
	baseOverheadMs    float64
	lastObservedAt    time.Time
}

// FeedbackObserver records SR data-path request outcomes and maintains bounded
// per-model latency, cache-hit, failure, and residual calibration summaries.
type FeedbackObserver struct {
	mu     sync.RWMutex
	cfg    FeedbackConfig
	models map[string]*modelFeedbackState
	events []FeedbackEvent
}

// NewFeedbackObserver creates a FeedbackObserver with normalized configuration.
func NewFeedbackObserver(cfg FeedbackConfig) *FeedbackObserver {
	defaults := DefaultFeedbackConfig()
	if cfg.WindowSize <= 0 {
		cfg.WindowSize = defaults.WindowSize
	}
	if cfg.EWMAAlpha <= 0 || cfg.EWMAAlpha > 1 {
		cfg.EWMAAlpha = defaults.EWMAAlpha
	}
	if cfg.MaxSampleAge <= 0 {
		cfg.MaxSampleAge = defaults.MaxSampleAge
	}
	if cfg.MinCalibSamples <= 0 {
		cfg.MinCalibSamples = defaults.MinCalibSamples
	}
	if cfg.DefaultPrefillMs <= 0 {
		cfg.DefaultPrefillMs = defaults.DefaultPrefillMs
	}
	if cfg.DefaultDecodeMs <= 0 {
		cfg.DefaultDecodeMs = defaults.DefaultDecodeMs
	}
	if cfg.DefaultBaseMs <= 0 {
		cfg.DefaultBaseMs = defaults.DefaultBaseMs
	}
	return &FeedbackObserver{
		cfg:    cfg,
		models: make(map[string]*modelFeedbackState),
	}
}

// Record ingests one completed request outcome from SR's response path.
func (o *FeedbackObserver) Record(event FeedbackEvent) {
	if o == nil || !o.cfg.Enabled {
		return
	}
	served := strings.TrimSpace(event.ServedModel)
	if served == "" {
		served = strings.TrimSpace(event.LogicalModel)
	}
	if served == "" {
		return
	}
	now := event.CompletedAt
	if now.IsZero() {
		now = time.Now()
		event.CompletedAt = now
	}

	o.mu.Lock()
	defer o.mu.Unlock()

	state := o.getOrCreateModelLocked(served)
	if logical := strings.TrimSpace(event.LogicalModel); logical != "" {
		state.logicalModels[logical] = struct{}{}
	}
	state.totalRequests++
	state.lastObservedAt = now

	if event.Succeeded {
		state.successfulRequests++
	} else {
		state.failedRequests++
	}
	if event.Timeout {
		state.timeoutRequests++
	}
	if event.FallbackTriggered {
		state.fallbackRequests++
	}
	if event.Switched {
		state.switchRequests++
	} else if strings.TrimSpace(event.PreviousModel) != "" {
		state.stayRequests++
	}

	alpha := o.cfg.EWMAAlpha

	var actualTTFTMs float64
	var hasTTFT bool
	if event.TTFTSeconds != nil && *event.TTFTSeconds > 0 && !math.IsNaN(*event.TTFTSeconds) && !math.IsInf(*event.TTFTSeconds, 0) {
		actualTTFTMs = *event.TTFTSeconds * 1000.0
		hasTTFT = true
		state.ewmaTTFTMs = updateEWMA(state.ewmaTTFTMs, actualTTFTMs, alpha)
		if event.Switched {
			state.switchEWMATTFTMs = updateEWMA(state.switchEWMATTFTMs, actualTTFTMs, alpha)
		} else {
			state.stayEWMATTFTMs = updateEWMA(state.stayEWMATTFTMs, actualTTFTMs, alpha)
		}
		state.ttftWindow = appendBoundedSample(state.ttftWindow, actualTTFTMs, now, o.cfg.WindowSize, o.cfg.MaxSampleAge)

		if event.PredictedTTFTMs != nil && *event.PredictedTTFTMs > 0 {
			state.ttftResidual.observe(*event.PredictedTTFTMs, actualTTFTMs, alpha)
		}
		if event.Switched && event.PredictedSwitchCostMs != nil && state.stayEWMATTFTMs != nil {
			realizedSwitchDelta := math.Max(actualTTFTMs-*state.stayEWMATTFTMs, 0)
			state.switchResidual.observe(*event.PredictedSwitchCostMs, realizedSwitchDelta, alpha)
		}
		// Online prefill slope calibration when prompt token count is known.
		if event.PromptTokens >= 64 {
			uncachedTokens := event.PromptTokens
			if event.CachedPromptTokensReported && event.CachedPromptTokens > 0 && event.CachedPromptTokens < event.PromptTokens {
				uncachedTokens = event.PromptTokens - event.CachedPromptTokens
			}
			if uncachedTokens >= 32 {
				netPrefillMs := math.Max(actualTTFTMs-state.baseOverheadMs, 1.0)
				observedPerToken := clampFloat(netPrefillMs/float64(uncachedTokens), 0.005, 5.0)
				state.prefillMsPerToken = alpha*observedPerToken + (1-alpha)*state.prefillMsPerToken
			}
		} else if event.PromptTokens > 0 && event.PromptTokens < 64 {
			observedBase := clampFloat(actualTTFTMs*0.7, 2.0, 500.0)
			state.baseOverheadMs = 0.5*alpha*observedBase + (1-0.5*alpha)*state.baseOverheadMs
		}
	}

	var actualTPOTMs float64
	if event.TPOTSeconds != nil && *event.TPOTSeconds > 0 && !math.IsNaN(*event.TPOTSeconds) && !math.IsInf(*event.TPOTSeconds, 0) {
		actualTPOTMs = *event.TPOTSeconds * 1000.0
		state.ewmaTPOTMs = updateEWMA(state.ewmaTPOTMs, actualTPOTMs, alpha)
		observedDecode := clampFloat(actualTPOTMs, 0.5, 250.0)
		state.decodeMsPerToken = alpha*observedDecode + (1-alpha)*state.decodeMsPerToken
	}

	if event.E2ESeconds != nil && *event.E2ESeconds > 0 && !math.IsNaN(*event.E2ESeconds) && !math.IsInf(*event.E2ESeconds, 0) {
		actualE2EMs := *event.E2ESeconds * 1000.0
		state.ewmaE2EMs = updateEWMA(state.ewmaE2EMs, actualE2EMs, alpha)
		state.e2eWindow = appendBoundedSample(state.e2eWindow, actualE2EMs, now, o.cfg.WindowSize, o.cfg.MaxSampleAge)

		if event.PredictedCompletionMs != nil && *event.PredictedCompletionMs > 0 {
			state.completionResidual.observe(*event.PredictedCompletionMs, actualE2EMs, alpha)
		}
		if actualTPOTMs == 0 && hasTTFT && event.CompletionTokens > 1 && actualE2EMs > actualTTFTMs {
			derivedTPOTMs := (actualE2EMs - actualTTFTMs) / float64(event.CompletionTokens)
			if derivedTPOTMs > 0 {
				state.ewmaTPOTMs = updateEWMA(state.ewmaTPOTMs, derivedTPOTMs, alpha)
				observedDecode := clampFloat(derivedTPOTMs, 0.5, 250.0)
				state.decodeMsPerToken = alpha*observedDecode + (1-alpha)*state.decodeMsPerToken
			}
		}
	}

	if event.CachedPromptTokensReported && event.PromptTokens > 0 && event.CachedPromptTokens >= 0 {
		ratio := clampFloat(float64(event.CachedPromptTokens)/float64(event.PromptTokens), 0, 1)
		state.cacheSamples++
		state.ewmaCacheRatio = updateEWMA(state.ewmaCacheRatio, ratio, alpha)
		if event.Switched {
			state.switchCacheSamples++
			state.ewmaSwitchCache = updateEWMA(state.ewmaSwitchCache, ratio, alpha)
		} else {
			state.stayCacheSamples++
			state.ewmaStayCache = updateEWMA(state.ewmaStayCache, ratio, alpha)
		}
	}

	if len(o.events) >= o.cfg.WindowSize*4 {
		o.events = append(o.events[1:], event)
	} else {
		o.events = append(o.events, event)
	}
}

// CalibrateFromBatch fits model latency and residual parameters from a batch of
// historical or replayed FeedbackEvents.
func (o *FeedbackObserver) CalibrateFromBatch(events []FeedbackEvent) int {
	if o == nil || len(events) == 0 {
		return 0
	}
	applied := 0
	for _, ev := range events {
		if strings.TrimSpace(ev.ServedModel) == "" && strings.TrimSpace(ev.LogicalModel) == "" {
			continue
		}
		o.Record(ev)
		applied++
	}
	return applied
}

// Summary returns the current calibrated feedback summary for a model.
func (o *FeedbackObserver) Summary(model string, modelIDs map[string]string) (ModelFeedbackSummary, bool) {
	if o == nil {
		return ModelFeedbackSummary{}, false
	}
	served := strings.TrimSpace(model)
	if mapped, ok := modelIDs[model]; ok && strings.TrimSpace(mapped) != "" {
		served = strings.TrimSpace(mapped)
	}
	o.mu.RLock()
	defer o.mu.RUnlock()

	state, ok := o.models[served]
	if !ok {
		// Check whether model matches a logical model alias recorded in any state.
		for _, candidate := range o.models {
			if _, exists := candidate.logicalModels[model]; exists {
				state = candidate
				ok = true
				break
			}
		}
	}
	if !ok || state == nil {
		return ModelFeedbackSummary{}, false
	}
	return o.buildSummaryLocked(state, time.Now()), true
}

// AllSummaries returns feedback summaries for all observed served models.
func (o *FeedbackObserver) AllSummaries() map[string]ModelFeedbackSummary {
	if o == nil {
		return nil
	}
	now := time.Now()
	o.mu.RLock()
	defer o.mu.RUnlock()

	out := make(map[string]ModelFeedbackSummary, len(o.models))
	for name, state := range o.models {
		out[name] = o.buildSummaryLocked(state, now)
	}
	return out
}

// RecentEvents returns a copy of the most recent recorded feedback events.
func (o *FeedbackObserver) RecentEvents(limit int) []FeedbackEvent {
	if o == nil {
		return nil
	}
	o.mu.RLock()
	defer o.mu.RUnlock()
	if len(o.events) == 0 {
		return nil
	}
	if limit <= 0 || limit >= len(o.events) {
		return slices.Clone(o.events)
	}
	return slices.Clone(o.events[len(o.events)-limit:])
}

func (o *FeedbackObserver) getOrCreateModelLocked(served string) *modelFeedbackState {
	if state, ok := o.models[served]; ok {
		return state
	}
	state := &modelFeedbackState{
		servedModel:       served,
		logicalModels:      make(map[string]struct{}),
		prefillMsPerToken: o.cfg.DefaultPrefillMs,
		decodeMsPerToken:  o.cfg.DefaultDecodeMs,
		baseOverheadMs:    o.cfg.DefaultBaseMs,
	}
	o.models[served] = state
	return state
}

func (o *FeedbackObserver) buildSummaryLocked(state *modelFeedbackState, now time.Time) ModelFeedbackSummary {
	logical := make([]string, 0, len(state.logicalModels))
	for name := range state.logicalModels {
		logical = append(logical, name)
	}
	slices.Sort(logical)

	var successRate, failureRate, timeoutRate, fallbackRate float64
	if state.totalRequests > 0 {
		total := float64(state.totalRequests)
		successRate = float64(state.successfulRequests) / total
		failureRate = float64(state.failedRequests) / total
		timeoutRate = float64(state.timeoutRequests) / total
		fallbackRate = float64(state.fallbackRequests) / total
	}

	var switchPenalty *float64
	if state.switchEWMATTFTMs != nil && state.stayEWMATTFTMs != nil {
		delta := math.Max(*state.switchEWMATTFTMs-*state.stayEWMATTFTMs, 0)
		switchPenalty = &delta
	}

	var lastAt *time.Time
	if !state.lastObservedAt.IsZero() {
		t := state.lastObservedAt
		lastAt = &t
	}

	return ModelFeedbackSummary{
		ServedModel:              state.servedModel,
		LogicalModels:            logical,
		TotalRequests:            state.totalRequests,
		SuccessfulRequests:       state.successfulRequests,
		FailedRequests:           state.failedRequests,
		TimeoutRequests:          state.timeoutRequests,
		FallbackRequests:         state.fallbackRequests,
		SwitchRequests:           state.switchRequests,
		StayRequests:             state.stayRequests,
		SuccessRate:              successRate,
		FailureRate:              failureRate,
		TimeoutRate:              timeoutRate,
		FallbackRate:             fallbackRate,
		EWMA_TTFTMs:              cloneFloat64Ptr(state.ewmaTTFTMs),
		EWMA_TPOTMs:              cloneFloat64Ptr(state.ewmaTPOTMs),
		EWMA_E2EMs:               cloneFloat64Ptr(state.ewmaE2EMs),
		SwitchEWMA_TTFTMs:        cloneFloat64Ptr(state.switchEWMATTFTMs),
		StayEWMA_TTFTMs:          cloneFloat64Ptr(state.stayEWMATTFTMs),
		ObservedSwitchPenaltyMs:  switchPenalty,
		ObservedCacheHitRatio:    cloneFloat64Ptr(state.ewmaCacheRatio),
		ObservedSwitchCacheRatio: cloneFloat64Ptr(state.ewmaSwitchCache),
		ObservedStayCacheRatio:   cloneFloat64Ptr(state.ewmaStayCache),
		CacheReportedSamples:     state.cacheSamples,
		TTFTQuantilesMs:          summarizeTimedSamples(state.ttftWindow, now, o.cfg.MaxSampleAge),
		E2EQuantilesMs:           summarizeTimedSamples(state.e2eWindow, now, o.cfg.MaxSampleAge),
		TTFTResidual:             state.ttftResidual.summary(o.cfg.MinCalibSamples),
		CompletionResidual:       state.completionResidual.summary(o.cfg.MinCalibSamples),
		SwitchCostResidual:       state.switchResidual.summary(o.cfg.MinCalibSamples),
		PrefillMsPerToken:        state.prefillMsPerToken,
		DecodeMsPerToken:         state.decodeMsPerToken,
		BaseOverheadMs:           state.baseOverheadMs,
		LastObservedAt:           lastAt,
	}
}

func updateEWMA(current *float64, sample, alpha float64) *float64 {
	if current == nil {
		v := sample
		return &v
	}
	v := alpha*sample + (1-alpha)*(*current)
	return &v
}

func appendBoundedSample(window []timedFloatSample, value float64, now time.Time, maxLen int, maxAge time.Duration) []timedFloatSample {
	cutoff := now.Add(-maxAge)
	filtered := window[:0]
	for _, item := range window {
		if !item.at.Before(cutoff) {
			filtered = append(filtered, item)
		}
	}
	filtered = append(filtered, timedFloatSample{value: value, at: now})
	if len(filtered) > maxLen {
		filtered = filtered[len(filtered)-maxLen:]
	}
	return filtered
}

func summarizeTimedSamples(window []timedFloatSample, now time.Time, maxAge time.Duration) *HistogramSummary {
	if len(window) == 0 {
		return nil
	}
	cutoff := now.Add(-maxAge)
	values := make([]float64, 0, len(window))
	var sum float64
	for _, item := range window {
		if !item.at.Before(cutoff) {
			values = append(values, item.value)
			sum += item.value
		}
	}
	if len(values) == 0 {
		return nil
	}
	slices.Sort(values)
	mean := sum / float64(len(values))
	p50 := sortedQuantile(values, 0.50)
	p90 := sortedQuantile(values, 0.90)
	p95 := sortedQuantile(values, 0.95)
	p99 := sortedQuantile(values, 0.99)
	return &HistogramSummary{
		SampleCount: uint64(len(values)),
		Mean:        &mean,
		P50:         &p50,
		P90:         &p90,
		P95:         &p95,
		P99:         &p99,
	}
}

func sortedQuantile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if q <= 0 {
		return sorted[0]
	}
	if q >= 1 {
		return sorted[len(sorted)-1]
	}
	pos := q * float64(len(sorted)-1)
	lower := int(math.Floor(pos))
	upper := int(math.Ceil(pos))
	if lower == upper {
		return sorted[lower]
	}
	weight := pos - float64(lower)
	return sorted[lower]*(1-weight) + sorted[upper]*weight
}

func clampFloat(v, minVal, maxVal float64) float64 {
	if v < minVal {
		return minVal
	}
	if v > maxVal {
		return maxVal
	}
	return v
}

// ValidateFeedbackEvent checks that a FeedbackEvent contains valid measurements.
func ValidateFeedbackEvent(event FeedbackEvent) error {
	if strings.TrimSpace(event.ServedModel) == "" && strings.TrimSpace(event.LogicalModel) == "" {
		return fmt.Errorf("feedback event requires logical_model or served_model")
	}
	if event.TTFTSeconds != nil && (*event.TTFTSeconds < 0 || math.IsNaN(*event.TTFTSeconds) || math.IsInf(*event.TTFTSeconds, 0)) {
		return fmt.Errorf("invalid ttft_seconds in feedback event")
	}
	if event.TPOTSeconds != nil && (*event.TPOTSeconds < 0 || math.IsNaN(*event.TPOTSeconds) || math.IsInf(*event.TPOTSeconds, 0)) {
		return fmt.Errorf("invalid tpot_seconds in feedback event")
	}
	if event.E2ESeconds != nil && (*event.E2ESeconds < 0 || math.IsNaN(*event.E2ESeconds) || math.IsInf(*event.E2ESeconds, 0)) {
		return fmt.Errorf("invalid e2e_seconds in feedback event")
	}
	return nil
}
