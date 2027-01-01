package selection

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// runtimeMetricsView captures a single observation for hard filters and
// ranking. Pressure no longer enters the weighted score: it only feeds Admit.
// Pricing, quality and observed latency remain the selector's existing signals.
func (s *MultiFactorSelector) runtimeMetricsView(ctx context.Context, input *SelectionContext) (*MultiFactorSelector, *SelectionContext, string, error) {
	cfg := *s.config
	cfg.RuntimeMetrics = nil
	// Pressure weights are ignored: capacity is an admission gate, not a fifth score.
	cfg.Weights.KVPressure = 0
	cfg.Weights.Headroom = 0
	cfg.Weights.Queue = 0
	cfg.Weights.CacheAffinity = 0
	s.mu.RLock()
	view := &MultiFactorSelector{
		config: &cfg, modelParams: s.modelParams,
		getInflight: s.getInflight, getLoad: s.getLoad,
		getTPOT: s.getTPOT, getTTFT: s.getTTFT,
	}
	s.mu.RUnlock()
	snapshot, err := s.config.RuntimeMetrics.Snapshot(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil, "", err
		}
		if s.config.RuntimeMetricsOnError == "local" {
			return view, input, "runtime_metrics=local:unavailable", nil
		}
		// Fail closed for routing: a plain error would be swallowed upstream as
		// "use the decision's first candidate" without admission.
		return nil, nil, "", fmt.Errorf("%w: runtime metrics unavailable: %w", ErrNoEligibleCandidates, err)
	}
	if snapshot.ObservedAt.IsZero() || snapshot.ObservedAt.After(time.Now()) {
		return nil, nil, "", fmt.Errorf("%w: invalid runtime metrics observation time", ErrNoEligibleCandidates)
	}
	filtered := *input
	filtered.CandidateModels = make([]config.ModelRef, 0, len(input.CandidateModels))
	models := make(map[string]runtimemetrics.Model, len(input.CandidateModels))
	for _, candidate := range input.CandidateModels {
		id := candidate.Model
		if mapped := s.config.RuntimeModelIDs[id]; mapped != "" {
			id = mapped
		}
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
			filtered.CandidateModels = append(filtered.CandidateModels, candidate)
		}
	}
	if len(filtered.CandidateModels) == 0 {
		// Do not let cheapest/first resurrect a model with no healthy replica.
		return nil, nil, "", fmt.Errorf("%w: runtime metrics report no available candidates", ErrNoEligibleCandidates)
	}
	demand := requestDemand(input)
	admitted, admitDiag := admitCandidates(filtered.CandidateModels, models, demand)
	if len(admitted) == 0 {
		return nil, nil, "", fmt.Errorf("%w: runtime metrics admit excluded every healthy candidate", ErrNoEligibleCandidates)
	}
	filtered.CandidateModels = admitted

	view.getInflight = func(model string) int { return models[model].Inflight }
	view.getLoad = func(model string) float64 { return models[model].Load }
	view.runtimeLoadUnknown = func(model string) bool {
		observed := models[model]
		return observed.HealthyPool && observed.HealthyReplicas == 0
	}
	// getPressure intentionally unset: scoring must not read capacity evidence.
	diag := fmt.Sprintf("runtime_metrics=external snapshot_age_ms=%d demand_tokens=%d %s",
		time.Since(snapshot.ObservedAt).Milliseconds(), demand.TokensNeeded, admitDiag)
	return view, &filtered, diag, nil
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

func requestDemand(input *SelectionContext) runtimemetrics.Demand {
	out := 0
	if input != nil {
		out = max(input.ExpectedOutputTokens, 0)
		if input.Forecast != nil {
			if value, ok := input.Forecast.Value(forecast.QuantityNextOutputTokens); ok && value > 0 {
				forecastOut := int(value)
				if out <= 0 || forecastOut < out {
					out = forecastOut
				}
			}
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
	view, filtered, diagnostic, err := s.runtimeMetricsView(ctx, input)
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
	return result, nil
}
