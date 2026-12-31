package selection

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

type runtimeObservationState struct {
	estimates map[string]runtimemetrics.CandidateExecutionEstimate
	pools     map[string]*runtimemetrics.ModelPoolEvidence
	manifest  *runtimemetrics.CapabilityManifest
}

// runtimeMetricsView captures a single observation for hard filters and
// ranking. Pressure no longer enters the weighted score: it only feeds Admit.
// Pricing, quality and observed latency remain the selector's existing signals,
// while SR-local execution estimates fill missing latency observations and
// attach switching-lifecycle and risk diagnostics for session policy.
func (s *MultiFactorSelector) runtimeMetricsView(
	ctx context.Context,
	input *SelectionContext,
) (*MultiFactorSelector, *SelectionContext, string, *runtimeObservationState, error) {
	cfg := *s.config
	cfg.RuntimeMetrics = nil
	// Pressure weights are ignored: capacity is an admission gate, not a fifth score.
	cfg.Weights.KVPressure = 0
	cfg.Weights.Headroom = 0
	cfg.Weights.Queue = 0
	cfg.Weights.CacheAffinity = 0
	s.mu.RLock()
	view := &MultiFactorSelector{
		config:      &cfg,
		modelParams: s.modelParams,
		getInflight: s.getInflight,
		getLoad:     s.getLoad,
		getTPOT:     s.getTPOT,
		getTTFT:     s.getTTFT,
	}
	s.mu.RUnlock()
	snapshot, err := s.config.RuntimeMetrics.Snapshot(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil, "", nil, err
		}
		if s.config.RuntimeMetricsOnError == "local" {
			return view, input, "runtime_metrics=local:unavailable", nil, nil
		}
		// Fail closed for routing: a plain error would be swallowed upstream as
		// "use the decision's first candidate" without admission.
		return nil, nil, "", nil, fmt.Errorf("%w: runtime metrics unavailable: %w", ErrNoEligibleCandidates, err)
	}
	if snapshot.ObservedAt.IsZero() || snapshot.ObservedAt.After(time.Now().Add(time.Second)) {
		return nil, nil, "", nil, fmt.Errorf("%w: invalid runtime metrics observation time", ErrNoEligibleCandidates)
	}
	filtered := *input
	filtered.CandidateModels = make([]config.ModelRef, 0, len(input.CandidateModels))
	models := make(map[string]runtimemetrics.Model, len(input.CandidateModels))
	pools := make(map[string]*runtimemetrics.ModelPoolEvidence, len(input.CandidateModels))
	servedNames := make(map[string]string, len(input.CandidateModels))

	for _, candidate := range input.CandidateModels {
		id := candidate.Model
		if mapped := s.config.RuntimeModelIDs[id]; mapped != "" {
			id = mapped
		}
		servedNames[candidate.Model] = id
		if model, ok := snapshot.Models[id]; ok && (model.HealthyReplicas > 0 || model.HealthyPool) {
			// Keep immediate feedback for this SR process between fleet refreshes.
			// Local and fleet counters overlap, so summing would double-count.
			// Their maximum is a lower bound on the combined outstanding demand.
			local := s.getInflight(candidate.Model)
			model.Inflight = max(model.Inflight, local)
			if model.HealthyReplicas > 0 {
				model.Load = math.Max(model.Load, float64(local)/float64(model.HealthyReplicas))
			}
			models[candidate.Model] = model
			if snapshot.Evidence != nil {
				if pool, exists := snapshot.Evidence.Pools[id]; exists {
					cp := pool.Clone()
					pools[candidate.Model] = &cp
				}
			}
			filtered.CandidateModels = append(filtered.CandidateModels, candidate)
		}
	}
	if len(filtered.CandidateModels) == 0 {
		// Do not let cheapest/first resurrect a model with no healthy replica.
		return nil, nil, "", nil, fmt.Errorf("%w: runtime metrics report no available candidates", ErrNoEligibleCandidates)
	}
	demand := requestDemand(input, s.config.ExpectedOutputTokens)
	admitted, admitDiag := admitCandidates(filtered.CandidateModels, models, demand)
	if len(admitted) == 0 {
		return nil, nil, "", nil, fmt.Errorf("%w: runtime metrics admit excluded every healthy candidate", ErrNoEligibleCandidates)
	}
	filtered.CandidateModels = admitted

	state := s.buildRuntimeObservationState(&filtered, snapshot, models, pools, servedNames)

	view.getInflight = func(model string) int { return models[model].Inflight }
	view.getLoad = func(model string) float64 { return models[model].Load }
	baseGetTTFT := view.getTTFT
	baseGetTPOT := view.getTPOT
	view.getTTFT = func(model string, percentile int) (float64, bool) {
		if baseGetTTFT != nil {
			if v, ok := baseGetTTFT(model, percentile); ok {
				return v, true
			}
		}
		if state != nil {
			if pool := state.pools[model]; pool != nil && pool.RouterMetrics != nil && pool.RouterMetrics.TTFTSeconds != nil {
				if v, ok := histogramSecondsAtPercentile(pool.RouterMetrics.TTFTSeconds, percentile); ok {
					return v, true
				}
			}
		}
		if s.config.RuntimeFeedback != nil {
			if summary, ok := s.config.RuntimeFeedback.Summary(model, s.config.RuntimeModelIDs); ok {
				if v, ok := feedbackLatencySeconds(&summary, true, percentile); ok {
					return v, true
				}
			}
		}
		return 0, false
	}
	view.getTPOT = func(model string, percentile int) (float64, bool) {
		if baseGetTPOT != nil {
			if v, ok := baseGetTPOT(model, percentile); ok {
				return v, true
			}
		}
		if state != nil {
			if pool := state.pools[model]; pool != nil && pool.RouterMetrics != nil && pool.RouterMetrics.TPOTSeconds != nil {
				if v, ok := histogramSecondsAtPercentile(pool.RouterMetrics.TPOTSeconds, percentile); ok {
					return v, true
				}
			}
		}
		if s.config.RuntimeFeedback != nil {
			if summary, ok := s.config.RuntimeFeedback.Summary(model, s.config.RuntimeModelIDs); ok {
				if v, ok := feedbackLatencySeconds(&summary, false, percentile); ok {
					return v, true
				}
			}
		}
		return 0, false
	}
	view.runtimeLoadUnknown = func(model string) bool {
		observed := models[model]
		return observed.HealthyPool && observed.HealthyReplicas == 0
	}
	// getPressure intentionally unset: scoring must not read capacity evidence.
	diag := fmt.Sprintf("runtime_metrics=external snapshot_age_ms=%d demand_tokens=%d %s",
		time.Since(snapshot.ObservedAt).Milliseconds(), demand.TokensNeeded, admitDiag)
	return view, &filtered, diag, state, nil
}

func (s *MultiFactorSelector) buildRuntimeObservationState(
	input *SelectionContext,
	snapshot runtimemetrics.Snapshot,
	models map[string]runtimemetrics.Model,
	pools map[string]*runtimemetrics.ModelPoolEvidence,
	servedNames map[string]string,
) *runtimeObservationState {
	state := &runtimeObservationState{
		estimates: make(map[string]runtimemetrics.CandidateExecutionEstimate, len(input.CandidateModels)),
		pools:     pools,
	}
	if snapshot.Evidence != nil {
		state.manifest = snapshot.Evidence.Manifest.Clone()
	}
	estimator := s.config.RuntimeEstimator
	if estimator == nil {
		estimator = runtimemetrics.NewEstimator(runtimemetrics.DefaultEstimatorConfig())
	}

	var prevModel, prevServed, sessionID string
	var turnIndex, cachedPrefix int
	var activeToolLoop, hasNonPortable, idleKnown, warmthKnown bool
	var idleSeconds, warmth float64
	if input.AgenticSession != nil {
		session := input.AgenticSession
		prevModel = strings.TrimSpace(session.PreviousModel)
		sessionID = session.ID
		turnIndex = session.TurnIndex
		activeToolLoop = session.ActiveToolLoop
		hasNonPortable = session.HasNonPortableContext
		idleKnown = session.IdleKnown
		idleSeconds = session.IdleFor.Seconds()
		warmthKnown = session.CacheWarmthOK
		warmth = session.CacheWarmth
		if session.CacheReceipt != nil {
			cachedPrefix = session.CacheReceipt.Usage.CachedInputTokens + session.CacheReceipt.Usage.CacheWriteTokens
		}
	} else if input.CacheAffinityCtx != nil {
		prevModel = strings.TrimSpace(input.CacheAffinityCtx.PreviousModel)
		turnIndex = input.CacheAffinityCtx.TurnIndex
		cachedPrefix = input.CacheAffinityCtx.HistoryTokens
	}
	if prevModel != "" {
		prevServed = prevModel
		if mapped := s.config.RuntimeModelIDs[prevModel]; mapped != "" {
			prevServed = mapped
		}
	}

	inTokens, outTokens := selectionTokenCounts(input)
	if outTokens <= 0 && s.config.ExpectedOutputTokens != nil {
		outTokens = max(*s.config.ExpectedOutputTokens, 0)
	}

	seen := make(map[string]bool, len(input.CandidateModels))
	for _, candidate := range input.CandidateModels {
		logical := candidate.Model
		if seen[logical] {
			continue
		}
		seen[logical] = true
		served := servedNames[logical]
		if served == "" {
			served = logical
		}
		pool := pools[logical]
		if pool == nil {
			if m, ok := models[logical]; ok {
				synth := synthesizePoolFromLegacyModel(served, m, snapshot.ObservedAt)
				pool = &synth
				pools[logical] = pool
			}
		}
		var fbSummary *runtimemetrics.ModelFeedbackSummary
		if s.config.RuntimeFeedback != nil {
			if summary, ok := s.config.RuntimeFeedback.Summary(logical, s.config.RuntimeModelIDs); ok {
				fbSummary = &summary
			} else if served != logical {
				if summary, ok := s.config.RuntimeFeedback.Summary(served, nil); ok {
					fbSummary = &summary
				}
			}
		}
		var sched *runtimemetrics.Scheduling
		if snapshot.Scheduling != nil {
			if mSched, ok := snapshot.Scheduling[served]; ok {
				cp := mSched
				sched = &cp
			} else if mSched, ok := snapshot.Scheduling[logical]; ok {
				cp := mSched
				sched = &cp
			}
		}
		est := estimator.Estimate(runtimemetrics.EstimationInput{
			LogicalModel:         logical,
			ServedModel:          served,
			PreviousModel:        prevModel,
			PreviousServedModel:  prevServed,
			SessionID:            firstNonEmptyStr(sessionID, input.SessionID),
			TurnIndex:            turnIndex,
			ActiveToolLoop:       activeToolLoop,
			HasNonPortableState:  hasNonPortable,
			IdleSeconds:          idleSeconds,
			IdleKnown:            idleKnown,
			PromptTokens:         inTokens,
			ExpectedOutputTokens: outTokens,
			CachedPrefixTokens:   cachedPrefix,
			CacheWarmth:          warmth,
			CacheWarmthKnown:     warmthKnown,
			MaxTTFTMs:            s.config.SLO.MaxTTFTMs,
			MaxTPOTMs:            s.config.SLO.MaxTPOTMs,
			Pool:                 pool,
			Scheduling:           sched,
			Feedback:             fbSummary,
			ObservedAt:           snapshot.ObservedAt,
		})
		state.estimates[logical] = est
	}
	return state
}

func synthesizePoolFromLegacyModel(modelID string, m runtimemetrics.Model, observedAt time.Time) runtimemetrics.ModelPoolEvidence {
	maxLoad := int(math.Ceil(m.Load))
	pool := runtimemetrics.ModelPoolEvidence{
		ServedModelID:          modelID,
		TotalWorkers:           max(m.HealthyReplicas, 1),
		HealthyRegularWorkers:  m.HealthyReplicas,
		RegularInflight:        m.Inflight,
		AverageRegularLoad:     m.Load,
		MaxWorkerLoad:          &maxLoad,
		TotalWaitingRequests:   m.Pressure.QueuedRequests,
		MaxWaitingRequests:     m.Pressure.QueuedRequests,
		WorstKVCacheUsage:      m.Pressure.KVUsage,
		PoolPrefixCacheHitRate: m.Pressure.CachedPromptRatio,
		SurfaceProvenance: map[runtimemetrics.Provenance]runtimemetrics.FieldProvenance{
			runtimemetrics.ProvenanceWorkers: {
				Source:     runtimemetrics.ProvenanceWorkers,
				State:      runtimemetrics.SupportAvailable,
				ObservedAt: &observedAt,
			},
		},
	}
	if m.HealthyPool && m.HealthyReplicas == 0 {
		pool.Disaggregated = &runtimemetrics.DisaggregatedPoolEvidence{
			Enabled:  true,
			Complete: true,
			Prefill:  &runtimemetrics.DisaggregatedStageEvidence{Stage: runtimemetrics.WorkerTypePrefill, TotalWorkers: 1, HealthyWorkers: 1},
			Decode:   &runtimemetrics.DisaggregatedStageEvidence{Stage: runtimemetrics.WorkerTypeDecode, TotalWorkers: 1, HealthyWorkers: 1},
		}
	}
	return pool
}

func firstNonEmptyStr(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return strings.TrimSpace(a)
	}
	return strings.TrimSpace(b)
}

func histogramSecondsAtPercentile(h *runtimemetrics.HistogramSummary, percentile int) (float64, bool) {
	if h == nil || h.SampleCount == 0 {
		return 0, false
	}
	switch {
	case percentile >= 99 && h.P99 != nil && *h.P99 > 0:
		return *h.P99, true
	case percentile >= 90 && h.P95 != nil && *h.P95 > 0:
		return *h.P95, true
	case percentile >= 50 && h.P50 != nil && *h.P50 > 0:
		return *h.P50, true
	case h.P95 != nil && *h.P95 > 0:
		return *h.P95, true
	case h.Mean != nil && *h.Mean > 0:
		return *h.Mean, true
	default:
		return 0, false
	}
}

func feedbackLatencySeconds(s *runtimemetrics.ModelFeedbackSummary, isTTFT bool, percentile int) (float64, bool) {
	if s == nil || s.SuccessfulRequests == 0 {
		return 0, false
	}
	if isTTFT {
		if s.TTFTQuantilesMs != nil {
			if ms, ok := histogramSecondsAtPercentile(s.TTFTQuantilesMs, percentile); ok && ms > 0 {
				return ms / 1000.0, true
			}
		}
		if s.EWMA_TTFTMs != nil && *s.EWMA_TTFTMs > 0 {
			return *s.EWMA_TTFTMs / 1000.0, true
		}
		return 0, false
	}
	if s.EWMA_TPOTMs != nil && *s.EWMA_TPOTMs > 0 {
		return *s.EWMA_TPOTMs / 1000.0, true
	}
	return 0, false
}

func (s *MultiFactorSelector) applyRuntimeLoadRanking(candidates []config.ModelRef) func() {
	if s.runtimeLoadUnknown == nil {
		return func() {}
	}
	s.runtimeLoadRankingDisabled = false
	for _, candidate := range candidates {
		if !s.runtimeLoadUnknown(candidate.Model) {
			continue
		}
		weights := s.config.Weights
		priorities := append([]MultiFactorPriority(nil), s.config.Objective.Priorities...)
		disableRuntimeLoadRanking(s.config)
		s.runtimeLoadRankingDisabled = true
		return func() {
			s.config.Weights = weights
			s.config.Objective.Priorities = priorities
		}
	}
	return func() {}
}

func disableRuntimeLoadRanking(cfg *MultiFactorConfig) {
	cfg.Weights.Load = 0
	if cfg.Objective.Strategy != config.MultiFactorObjectiveLexicographic {
		return
	}
	priorities := append([]MultiFactorPriority(nil), cfg.Objective.Priorities...)
	filtered := priorities[:0]
	for _, priority := range priorities {
		if priority.Factor != config.MultiFactorFactorLoad {
			filtered = append(filtered, priority)
		}
	}
	cfg.Objective.Priorities = filtered
}

func requestDemand(input *SelectionContext, expected *int) runtimemetrics.Demand {
	out := 0
	if input != nil {
		out = max(input.ExpectedOutputTokens, 0)
	}
	if expected != nil {
		if out <= 0 || *expected < out {
			out = *expected
		}
	}
	in := 0
	if input != nil {
		in = max(input.InputTokens, 0)
	}
	affinity := false
	if input != nil {
		affinity = strings.TrimSpace(input.SessionID) != "" || len(input.ConversationHistory) > 0
	}
	return runtimemetrics.Demand{TokensNeeded: in + out, Affinity: affinity}
}

// admitCandidates keeps feasible and unknown pools. Infeasible pools are
// dropped. Queue hotspots prefer peer-relative comparison among pools that
// actually exposed a queue. Unobserved peers are omitted so missing
// diagnostics cannot invent idle (0) and distort relativity; when fewer than
// two observations remain, QueueHot falls back to the absolute depth.
func admitCandidates(candidates []config.ModelRef, models map[string]runtimemetrics.Model, demand runtimemetrics.Demand) ([]config.ModelRef, string) {
	peerQueues := make([]uint64, 0, len(candidates))
	for _, candidate := range candidates {
		if q := models[candidate.Model].Pressure.QueuedRequests; q != nil {
			peerQueues = append(peerQueues, *q)
		}
	}
	kept := make([]config.ModelRef, 0, len(candidates))
	reasons := make([]string, 0, len(candidates))
	infeasible := 0
	unknown := 0
	feasible := 0
	for _, candidate := range candidates {
		model := models[candidate.Model]
		verdict, reason := runtimemetrics.Admit(demand, model.Pressure)
		// Queue relativity is itself decision-grade when peers expose queues.
		// Apply it for Feasible and Unknown: a hotspot should not require KV
		// evidence first, and missing KV must not disable queue admission.
		if verdict != runtimemetrics.Infeasible &&
			runtimemetrics.QueueHot(model.Pressure.QueuedRequests, peerQueues) {
			verdict, reason = runtimemetrics.Infeasible, "queue"
		}
		switch verdict {
		case runtimemetrics.Infeasible:
			infeasible++
			reasons = append(reasons, candidate.Model+"="+reason)
			continue
		case runtimemetrics.Unknown:
			unknown++
		default:
			feasible++
		}
		kept = append(kept, candidate)
	}
	diag := fmt.Sprintf("admit=feasible:%d,unknown:%d,infeasible:%d", feasible, unknown, infeasible)
	if len(reasons) > 0 {
		diag += " excluded=[" + strings.Join(reasons, ",") + "]"
	}
	return kept, diag
}

func (s *MultiFactorSelector) selectWithRuntimeMetrics(ctx context.Context, input *SelectionContext) (*SelectionResult, error) {
	view, filtered, diagnostic, state, err := s.runtimeMetricsView(ctx, input)
	if err != nil {
		return nil, err
	}
	result, err := view.Select(ctx, filtered)
	if err != nil {
		return nil, err
	}
	if view.runtimeLoadRankingDisabled {
		diagnostic += " load=unknown_pd"
	}
	result.Reasoning += "; " + diagnostic
	if result.EligibleModels == nil && filtered != input {
		result.EligibleModels = append([]config.ModelRef{}, filtered.CandidateModels...)
	}
	if state != nil {
		if len(state.estimates) > 0 {
			result.RuntimeExecutionEstimates = state.estimates
		}
		if state.manifest != nil {
			result.RuntimeManifest = state.manifest
		}
		result.RuntimeDispatchPlan = s.buildRuntimeDispatchPlan(input, result.SelectedModel, state)
	}
	return result, nil
}

func (s *MultiFactorSelector) buildRuntimeDispatchPlan(
	input *SelectionContext,
	selectedModel string,
	state *runtimeObservationState,
) *runtimemetrics.DispatchPlan {
	if strings.TrimSpace(selectedModel) == "" {
		return nil
	}
	mapper := s.config.RuntimeDispatch
	if mapper == nil {
		cfg := runtimemetrics.DefaultDispatchConfig()
		cfg.ModelIDs = s.config.RuntimeModelIDs
		mapper = runtimemetrics.NewDispatchMapper(cfg)
	}
	var prevModel, sessionID, userID, prefixText string
	var turnIndex int
	var activeToolLoop bool
	if input != nil {
		sessionID = input.SessionID
		userID = input.UserID
		if len(input.ConversationHistory) > 0 {
			prefixText = input.ConversationHistory[0]
		} else {
			prefixText = input.Query
		}
		if input.AgenticSession != nil {
			prevModel = strings.TrimSpace(input.AgenticSession.PreviousModel)
			if sessionID == "" {
				sessionID = input.AgenticSession.ID
			}
			if userID == "" {
				userID = input.AgenticSession.UserID
			}
			turnIndex = input.AgenticSession.TurnIndex
			activeToolLoop = input.AgenticSession.ActiveToolLoop
		}
	}
	var pool *runtimemetrics.ModelPoolEvidence
	var manifest *runtimemetrics.CapabilityManifest
	if state != nil {
		pool = state.pools[selectedModel]
		manifest = state.manifest
	}
	plan, err := mapper.Plan(runtimemetrics.DispatchInput{
		LogicalModel:     selectedModel,
		PreviousModel:    prevModel,
		DecisionName:     input.DecisionName,
		SessionID:        sessionID,
		UserID:           userID,
		TurnIndex:        turnIndex,
		ActiveToolLoop:   activeToolLoop,
		Switched:         prevModel != "" && prevModel != selectedModel,
		SystemPrefixText: prefixText,
		Pool:             pool,
		Manifest:         manifest,
	})
	if err != nil {
		return nil
	}
	return &plan
}
