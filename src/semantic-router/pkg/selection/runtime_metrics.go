package selection

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// runtimeMetricsView captures a single observation for both hard filters and
// ranking. A view owns no mutable state and cannot replace the parent's sources
// while another request is selecting. Pricing, quality and observed latency
// remain the selector's existing signals; the adapter supplies only fleet facts.
func (s *MultiFactorSelector) runtimeMetricsView(ctx context.Context, input *SelectionContext) (*MultiFactorSelector, *SelectionContext, string, error) {
	cfg := *s.config
	cfg.RuntimeMetrics = nil
	s.mu.RLock()
	view := &MultiFactorSelector{
		config: &cfg, modelParams: s.modelParams,
		getInflight: s.getInflight, getLoad: s.getLoad,
		getTPOT: s.getTPOT, getTTFT: s.getTTFT,
	}
	s.mu.RUnlock()
	snapshot, err := s.config.RuntimeMetrics.Snapshot(ctx)
	if err != nil {
		if ctx.Err() == nil && s.config.RuntimeMetricsOnError == "local" {
			return view, input, "runtime_metrics=local:unavailable", nil
		}
		return nil, nil, "", fmt.Errorf("runtime metrics unavailable: %w", err)
	}
	if snapshot.ObservedAt.IsZero() || snapshot.ObservedAt.After(time.Now()) {
		return nil, nil, "", fmt.Errorf("invalid runtime metrics observation time")
	}
	filtered := *input
	filtered.CandidateModels = make([]config.ModelRef, 0, len(input.CandidateModels))
	models := make(map[string]runtimemetrics.Model, len(input.CandidateModels))
	for _, candidate := range input.CandidateModels {
		id := candidate.Model
		if mapped := s.config.RuntimeModelIDs[id]; mapped != "" {
			id = mapped
		}
		if model, ok := snapshot.Models[id]; ok && model.HealthyReplicas > 0 {
			// Keep immediate feedback for this SR process between fleet refreshes.
			// Local and fleet counters overlap, so summing would double-count.
			// Their maximum is a lower bound on the combined outstanding demand.
			local := s.getInflight(candidate.Model)
			model.Inflight = max(model.Inflight, local)
			model.Load = math.Max(model.Load, float64(local)/float64(model.HealthyReplicas))
			models[candidate.Model] = model
			filtered.CandidateModels = append(filtered.CandidateModels, candidate)
		}
	}
	if len(filtered.CandidateModels) == 0 {
		// Do not let cheapest/first resurrect a model with no healthy replica.
		return nil, nil, "", fmt.Errorf("%w: runtime metrics report no available candidates", ErrNoEligibleCandidates)
	}
	view.getInflight = func(model string) int { return models[model].Inflight }
	view.getLoad = func(model string) float64 { return models[model].Load }
	view.getPressure = func(model string) runtimemetrics.Pressure { return models[model].Pressure }
	return view, &filtered, fmt.Sprintf("runtime_metrics=external snapshot_age_ms=%d", time.Since(snapshot.ObservedAt).Milliseconds()), nil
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
	result.Reasoning += "; " + diagnostic
	if result.EligibleModels == nil && filtered != input {
		result.EligibleModels = append([]config.ModelRef{}, filtered.CandidateModels...)
	}
	return result, nil
}
