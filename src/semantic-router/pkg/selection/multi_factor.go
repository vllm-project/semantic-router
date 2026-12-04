/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package selection

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

// MultiFactorConfig configures the multi_factor selector that compares raw
// quality / latency / cost / load signals with either a weighted or ordered
// objective. Optional hard ceilings prune candidates before optimization.
type MultiFactorConfig struct {
	RuntimeMetrics        runtimemetrics.Source
	RuntimeMetricsOnError string
	RuntimeModelIDs       map[string]string
	ExpectedOutputTokens  *int
	Objective             MultiFactorObjective
	Weights               MultiFactorWeights
	SLO                   MultiFactorSLO
	QualityIndex          string
	QualityOnMissing      string
	QualityMinCoverage    float64
	QualityMinScore       *float64
	LatencyPercentile     int
	LatencyMetric         string
	OnNoCandidates        string
	// Estimates, when set, asks for per-request candidate estimates: in
	// observe mode they are recorded, in apply mode the objective reads them.
	Estimates *MultiFactorEstimates
}

// MultiFactorObjective selects weighted, ordered lexicographic, or utility
// comparison. Utility reads the candidate estimates; without them it compares
// with Weights, as weighted does.
type MultiFactorObjective struct {
	Strategy   string
	Priorities []MultiFactorPriority
	// ValuePerSuccess is the utility objective's value of one correct answer,
	// in the candidates' pricing currency.
	ValuePerSuccess float64
}

// MultiFactorPriority retains candidates within a relative Tolerance of the
// best raw value for Factor before the next priority is applied.
type MultiFactorPriority struct {
	Factor    string
	Tolerance float64
}

// MultiFactorWeights are the per-signal weights in the scoring formula
// score = wQ*quality + wL*latency + wC*cost + wLoad*load.
// The scheduling weights are opt-in analysis factors from the runtime metrics
// adapter. They default to 0, so omitting them preserves existing behavior.
// Negative values are clamped to zero. Weights are normalized to sum to 1
// at selector construction.
type MultiFactorWeights struct {
	Quality float64
	Latency float64
	Cost    float64
	Load    float64
	// Pressure factors read runtimemetrics.Pressure. Each is opt-in (default 0)
	// and is skipped for a candidate whose observation is unavailable.
	KVPressure    float64
	Headroom      float64
	Queue         float64
	CacheAffinity float64
}

// MultiFactorSLO sets hard ceilings: any candidate exceeding a non-zero
// ceiling is removed before scoring. A zero value means "no ceiling".
type MultiFactorSLO struct {
	MaxTPOTMs    float64
	MaxTTFTMs    float64
	MaxCostPer1M float64
	MaxInflight  int
	// MaxEstimatedCost caps a candidate's estimated request cost. It holds
	// only when the candidate estimates choose the selection.
	MaxEstimatedCost float64
}

// Defaults captured for documentation + tests.
const (
	defaultMFLatencyPercentile = 95
	defaultMFOnNoCandidates    = "cheapest"
)

// DefaultMultiFactorConfig returns the balanced default (equal weights, no
// SLOs, p95 latency, "cheapest" fallback).
func DefaultMultiFactorConfig() *MultiFactorConfig {
	return &MultiFactorConfig{
		Objective: MultiFactorObjective{Strategy: config.MultiFactorObjectiveWeighted},
		Weights: MultiFactorWeights{
			Quality: 0.25,
			Latency: 0.25,
			Cost:    0.25,
			Load:    0.25,
		},
		LatencyPercentile: defaultMFLatencyPercentile,
		OnNoCandidates:    defaultMFOnNoCandidates,
		QualityOnMissing:  config.QualityEvidenceOnMissingDisable,
	}
}

// MultiFactorSelector implements MethodMultiFactor.
type MultiFactorSelector struct {
	config *MultiFactorConfig

	mu          sync.RWMutex
	modelParams map[string]config.ModelParams

	// Injectable for tests; production points at the real package globals.
	getInflight func(model string) int
	getLoad     func(model string) float64
	getTPOT     func(model string, percentile int) (float64, bool)
	getTTFT     func(model string, percentile int) (float64, bool)
	// getPressure returns the adapter's capacity evidence; nil fields mean
	// unavailable. It is nil when no runtime metrics source is configured.
	getPressure func(model string) runtimemetrics.Pressure
}

// NewMultiFactorSelector builds a selector with the given config and the
// production signal sources. Weights are clamped non-negative and normalized
// to sum to 1.
func NewMultiFactorSelector(cfg *MultiFactorConfig) *MultiFactorSelector {
	if cfg == nil {
		cfg = DefaultMultiFactorConfig()
	}
	normalizeWeights(&cfg.Weights)
	normalizeMultiFactorObjective(&cfg.Objective)
	if cfg.LatencyPercentile <= 0 || cfg.LatencyPercentile > 100 {
		cfg.LatencyPercentile = defaultMFLatencyPercentile
	}
	if cfg.OnNoCandidates == "" {
		cfg.OnNoCandidates = defaultMFOnNoCandidates
	}
	if cfg.QualityOnMissing == "" {
		cfg.QualityOnMissing = config.QualityEvidenceOnMissingDisable
	}
	return &MultiFactorSelector{
		config:      cfg,
		modelParams: make(map[string]config.ModelParams),
		getInflight: inflight.Get,
		getTPOT:     latency.GetTPOTPercentile,
		getTTFT:     latency.GetTTFTPercentile,
	}
}

// Method returns MethodMultiFactor.
func (s *MultiFactorSelector) Method() SelectionMethod {
	return MethodMultiFactor
}

// InitializeFromConfig captures per-model quality + pricing for use by Select.
func (s *MultiFactorSelector) InitializeFromConfig(modelConfig map[string]config.ModelParams) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.modelParams = make(map[string]config.ModelParams, len(modelConfig))
	for k, v := range modelConfig {
		s.modelParams[k] = v
	}
}

// Select applies hard eligibility filters, then the configured objective.
// With candidate estimates on, it asks for the estimates of the candidates
// within the SLO ceilings. In observe mode it asks once the selection is
// made, so the selection, including the live load and latency it reads, is
// the one made without estimates; the estimates and the candidate the
// objective would choose with them are recorded in the trace. In apply mode
// it asks first, and the objective chooses with them.
func (s *MultiFactorSelector) Select(ctx context.Context, selCtx *SelectionContext) (*SelectionResult, error) {
	if err := ValidateSelectionContext(selCtx); err != nil {
		return nil, err
	}
	if s.config.RuntimeMetrics != nil {
		return s.selectWithRuntimeMetrics(ctx, selCtx)
	}
	if len(selCtx.CandidateDemands) > 0 && s.config.ExpectedOutputTokens == nil {
		return nil, fmt.Errorf("automatic output requires multi_factor.expected_output_tokens as a cost forecast")
	}
	if len(selCtx.CandidateModels) == 0 {
		return nil, fmt.Errorf("no candidate models provided")
	}

	s.mu.RLock()
	defer s.mu.RUnlock()

	eligible, dropped := s.applySLOFilter(selCtx.CandidateModels, selCtx)
	if len(eligible) == 0 {
		return s.applyNoCandidatePolicy(selCtx, "slo", len(dropped))
	}
	var result *SelectionResult
	var err error
	if s.config.Estimates.applies() {
		result, err = s.selectApplyingEstimates(ctx, selCtx, eligible, dropped)
	} else {
		signals := s.gatherSignals(eligible, selCtx)
		snapshot := slices.Clone(signals)
		result, err = s.selectWithinSLO(selCtx, eligible, dropped, signals, nil)
		if err == nil {
			result = resultWithEstimates(result, s.observeEstimates(ctx, selCtx, eligible, dropped, snapshot, result))
		}
	}
	if err == nil && result.CandidateScores != nil {
		logging.Infof("[MultiFactor] candidates=%d -> %s (score=%.4f confidence=%.2f, dropped_by_slo=%d)",
			len(selCtx.CandidateModels), result.SelectedModel, result.Score, result.Confidence, len(dropped))
	}
	return result, err
}

// selectWithinSLO chooses among the candidates within the SLO ceilings, from
// their signals: quality floor and evidence policy, then the objective, or
// the no-candidate policy when no candidate remains. With estimates, which
// must cover every candidate, it first removes the candidates over the
// estimated cost ceiling, and the objective compares estimated quality and
// cost; the no-candidate policy's cheapest candidate is then the one with the
// lowest estimated cost.
func (s *MultiFactorSelector) selectWithinSLO(
	selCtx *SelectionContext,
	kept, dropped []config.ModelRef,
	signals []signalSet,
	estimates *selectiontrace.CandidateEstimates,
) (*SelectionResult, error) {
	noCandidates := s.applyNoCandidatePolicy
	var estimated map[CandidateID]selectiontrace.CandidateEstimate
	estimatedCostExcluded := 0
	if estimates != nil {
		estimated = estimatesByCandidate(estimates)
		eligible := kept
		noCandidates = func(requestCtx *SelectionContext, cause string, excluded int) (*SelectionResult, error) {
			return s.applyEstimatedNoCandidatePolicy(requestCtx, eligible, estimated, cause, excluded)
		}
		kept, signals, estimatedCostExcluded = s.applyEstimatedCostCeiling(kept, signals, estimated)
		if len(kept) == 0 {
			return noCandidates(selCtx, "estimated_cost", estimatedCostExcluded)
		}
	}
	kept, signals, qualityFloorExcluded := s.applyQualityFloor(kept, signals)
	if len(kept) == 0 {
		return noCandidates(selCtx, "quality_floor", qualityFloorExcluded)
	}
	kept, signals, qualityExcluded, qualityDisabled := s.applyQualityEvidencePolicy(kept, signals)
	if len(kept) == 0 {
		return noCandidates(selCtx, "quality_evidence", qualityExcluded)
	}
	applied := estimated != nil
	if applied {
		applyEstimatedSignals(signals, estimated)
	}
	mins, maxs := signalExtrema(signals)
	bestIdx, allScores, bestScore, secondBest, survivors, trace := s.chooseCandidate(signals, mins, maxs, selCtx.CacheAffinityCtx, applied)

	chosen := kept[bestIdx]
	confidence := 0.5
	if !math.IsInf(secondBest, -1) && bestScore > 0 {
		gap := bestScore - secondBest
		if gap < 0 {
			gap = 0
		}
		confidence = math.Min(1.0, gap/bestScore+0.5)
	} else if len(kept) == 1 {
		confidence = 1.0
	}

	selectedEvidence := signals[bestIdx].evidence
	if !signals[bestIdx].hasQ {
		selectedEvidence = nil
	}
	reasoning := fmt.Sprintf(
		"multi_factor: objective=%s weights{q=%.2f l=%.2f c=%.2f L=%.2f} quality_index=%q quality_missing=%s quality_min_coverage=%.2f quality_disabled=%t latency_metric=%q latency_p%d, kept=%d, dropped=%d, quality_floor_excluded=%d, quality_excluded=%d; %s",
		s.objectiveDescription(applied),
		s.config.Weights.Quality, s.config.Weights.Latency,
		s.config.Weights.Cost, s.config.Weights.Load,
		s.config.QualityIndex, s.config.QualityOnMissing, s.config.QualityMinCoverage, qualityDisabled,
		s.config.LatencyMetric, s.config.LatencyPercentile, len(kept), len(dropped), qualityFloorExcluded, qualityExcluded,
		evidenceDiagnostic(selectedEvidence),
	)
	if applied {
		reasoning += fmt.Sprintf("; estimates applied, estimated_cost_excluded=%d", estimatedCostExcluded)
	}

	return &SelectionResult{
		EligibleModels:    s.eligibleModels(kept, survivors, applied),
		SelectedModel:     chosen.Model,
		SelectedCandidate: &chosen,
		LoRAName:          chosen.LoRAName,
		Score:             bestScore,
		Confidence:        confidence,
		Method:            MethodMultiFactor,
		Tier:              TierSupported,
		Reasoning:         reasoning,
		AllScores:         allScores.Diagnostics(),
		CandidateScores:   allScores,
		MultiFactor:       trace,
	}, nil
}

// Weighted soft ranking does not restrict configured tier/global learning.
// Hard filters and lexicographic priority bands do: downstream choices must
// remain within the exact survivors, including when all factors are unavailable.
// The estimated cost ceiling is a hard filter when the estimates are applied.
func (s *MultiFactorSelector) eligibleModels(kept []config.ModelRef, survivors []int, applied bool) []config.ModelRef {
	if survivors != nil {
		eligible := make([]config.ModelRef, 0, len(survivors))
		for _, index := range survivors {
			eligible = append(eligible, kept[index])
		}
		return eligible
	}
	slo := s.config.SLO
	if !applied {
		slo.MaxEstimatedCost = 0
	}
	if slo == (MultiFactorSLO{}) && s.config.QualityMinScore == nil &&
		(!s.qualityRelevant() || s.config.QualityOnMissing != config.QualityEvidenceOnMissingExclude) {
		return nil
	}
	return append([]config.ModelRef{}, kept...)
}

type signalSet struct {
	candidate     config.ModelRef
	model         string
	quality       float64
	hasQ          bool
	evidence      *modelcatalog.IndexResult
	latency       float64
	hasLat        bool
	latencyMetric string
	cost          float64
	hasCost       bool
	load          float64
	kvPressure    float64 // squared usage ratio: pressure near full dominates
	hasKV         bool
	headroom      float64
	hasHeadroom   bool
	queue         float64
	hasQueue      bool
	cacheAffinity float64
	hasCache      bool
}

func (s *MultiFactorSelector) gatherSignals(candidates []config.ModelRef, selCtx *SelectionContext) []signalSet {
	out := make([]signalSet, 0, len(candidates))
	for _, c := range candidates {
		sig := signalSet{candidate: c, model: c.Model}
		if params, ok := s.modelParams[c.Model]; ok {
			if result, available := params.EvidenceResultAt(s.config.QualityIndex, c.ReasoningEffort); available &&
				result.Coverage >= s.config.QualityMinCoverage {
				sig.quality = *result.Score
				sig.hasQ = true
				sig.evidence = &result
			}
			if cost, available := estimatedRequestCost(params.Pricing, s.costContext(c.Model, selCtx)); available {
				sig.cost = cost
				sig.hasCost = true
			}
		}
		if v, ok, metric := s.latencyMeasurement(c.Model); ok {
			sig.latency = v
			sig.hasLat = true
			sig.latencyMetric = metric
		}
		sig.load = float64(s.getInflight(c.Model))
		if s.getLoad != nil {
			sig.load = s.getLoad(c.Model)
		}
		if s.getPressure != nil {
			sig.applyPressure(s.getPressure(c.Model))
		}
		out = append(out, sig)
	}
	return out
}

// applyPressure copies available capacity evidence. KV usage is squared so a
// nearly full cache is penalized far more than a half-full one; the other
// fields keep their units.
func (sig *signalSet) applyPressure(p runtimemetrics.Pressure) {
	if p.KVUsage != nil {
		sig.kvPressure, sig.hasKV = *p.KVUsage**p.KVUsage, true
	}
	if p.HeadroomTokens != nil {
		sig.headroom, sig.hasHeadroom = float64(*p.HeadroomTokens), true
	}
	if p.QueuedRequests != nil {
		sig.queue, sig.hasQueue = float64(*p.QueuedRequests), true
	}
	if p.CachedPromptRatio != nil {
		sig.cacheAffinity, sig.hasCache = *p.CachedPromptRatio, true
	}
}

func (s *MultiFactorSelector) applyQualityFloor(
	candidates []config.ModelRef,
	signals []signalSet,
) ([]config.ModelRef, []signalSet, int) {
	if s.config.QualityMinScore == nil {
		return candidates, signals, 0
	}
	keptCandidates := make([]config.ModelRef, 0, len(candidates))
	keptSignals := make([]signalSet, 0, len(signals))
	excluded := 0
	for index, signal := range signals {
		if !signal.hasQ || signal.quality < *s.config.QualityMinScore {
			excluded++
			continue
		}
		keptCandidates = append(keptCandidates, candidates[index])
		keptSignals = append(keptSignals, signal)
	}
	return keptCandidates, keptSignals, excluded
}

func (s *MultiFactorSelector) applyQualityEvidencePolicy(
	candidates []config.ModelRef,
	signals []signalSet,
) ([]config.ModelRef, []signalSet, int, bool) {
	if !s.qualityRelevant() {
		return candidates, signals, 0, false
	}
	missing := 0
	for _, signal := range signals {
		if !signal.hasQ {
			missing++
		}
	}
	if missing == 0 {
		return candidates, signals, 0, false
	}
	if s.config.QualityOnMissing == config.QualityEvidenceOnMissingExclude {
		keptCandidates := make([]config.ModelRef, 0, len(candidates)-missing)
		keptSignals := make([]signalSet, 0, len(signals)-missing)
		for index, signal := range signals {
			if !signal.hasQ {
				continue
			}
			keptCandidates = append(keptCandidates, candidates[index])
			keptSignals = append(keptSignals, signal)
		}
		return keptCandidates, keptSignals, missing, false
	}
	for index := range signals {
		signals[index].hasQ = false
	}
	return candidates, signals, 0, true
}

// qualityRelevant reports whether the objective without estimates reads
// quality; a utility objective then compares with Weights.
func (s *MultiFactorSelector) qualityRelevant() bool {
	if s.config.Objective.Strategy != config.MultiFactorObjectiveLexicographic {
		return s.config.Weights.Quality > 0
	}
	for _, priority := range s.config.Objective.Priorities {
		if priority.Factor == config.MultiFactorFactorQuality {
			return true
		}
	}
	return false
}

// latencyMeasurement keeps explicitly selected metrics comparable across candidates.
// Missing measurements stay unavailable; another metric cannot fill the gap.
// Omission retains the legacy TPOT-prioritized behavior.
func (s *MultiFactorSelector) latencyMeasurement(model string) (float64, bool, string) {
	switch s.config.LatencyMetric {
	case "ttft":
		value, available := s.getTTFT(model, s.config.LatencyPercentile)
		return value, available, "ttft"
	case "tpot":
		value, available := s.getTPOT(model, s.config.LatencyPercentile)
		return value, available, "tpot"
	}
	if v, ok := s.getTPOT(model, s.config.LatencyPercentile); ok {
		return v, true, "tpot"
	}
	if v, ok := s.getTTFT(model, s.config.LatencyPercentile); ok {
		return v, true, "ttft"
	}
	return 0, false, ""
}

// CandidateEligible rechecks hard filters without invoking on_no_candidates
// fallbacks, for one exact candidate: a model may expose several reasoning
// efforts with different evidence.
func (s *MultiFactorSelector) CandidateEligible(selCtx *SelectionContext, candidate config.ModelRef) bool {
	if selCtx == nil {
		return false
	}
	if s.config.RuntimeMetrics != nil {
		view, input, _, err := s.runtimeMetricsView(context.Background(), selCtx)
		return err == nil && view.CandidateEligible(input, candidate)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	kept, _ := s.applySLOFilter(selCtx.CandidateModels, selCtx)
	signals := s.gatherSignals(kept, selCtx)
	kept, signals, _ = s.applyQualityFloor(kept, signals)
	kept, _, _, _ = s.applyQualityEvidencePolicy(kept, signals)
	for _, ref := range kept {
		if CandidateIdentity(ref) == CandidateIdentity(candidate) {
			return true
		}
	}
	return false
}

func (s *MultiFactorSelector) applySLOFilter(candidates []config.ModelRef, selCtx *SelectionContext) (kept, dropped []config.ModelRef) {
	for _, c := range candidates {
		if reason, drop := s.exceedsSLO(c.Model, selCtx); drop {
			logging.Debugf("[MultiFactor] dropping %s by SLO: %s", c.Model, reason)
			dropped = append(dropped, c)
			continue
		}
		kept = append(kept, c)
	}
	return kept, dropped
}

func (s *MultiFactorSelector) exceedsSLO(model string, selCtx *SelectionContext) (string, bool) {
	slo := s.config.SLO

	if slo.MaxTPOTMs > 0 {
		if v, ok := s.getTPOT(model, s.config.LatencyPercentile); ok && v*1000 > slo.MaxTPOTMs {
			return fmt.Sprintf("tpot_p%d=%.1fms>%.1fms", s.config.LatencyPercentile, v*1000, slo.MaxTPOTMs), true
		}
	}
	if slo.MaxTTFTMs > 0 {
		if v, ok := s.getTTFT(model, s.config.LatencyPercentile); ok && v*1000 > slo.MaxTTFTMs {
			return fmt.Sprintf("ttft_p%d=%.1fms>%.1fms", s.config.LatencyPercentile, v*1000, slo.MaxTTFTMs), true
		}
	}
	if slo.MaxCostPer1M > 0 {
		if params, ok := s.modelParams[model]; ok {
			if rate, available := effectiveCostPer1M(params.Pricing, s.costContext(model, selCtx)); available && rate > slo.MaxCostPer1M {
				return fmt.Sprintf("cost=$%.2f>$%.2f per 1M", rate, slo.MaxCostPer1M), true
			}
		}
	}
	if slo.MaxInflight > 0 {
		if got := s.getInflight(model); got > slo.MaxInflight {
			return fmt.Sprintf("inflight=%d>%d", got, slo.MaxInflight), true
		}
	}
	return "", false
}

func (s *MultiFactorSelector) applyNoCandidatePolicy(selCtx *SelectionContext, cause string, excluded int) (*SelectionResult, error) {
	switch strings.ToLower(s.config.OnNoCandidates) {
	case "fail":
		return nil, fmt.Errorf(
			"%w: multi_factor excluded all %d candidates by %s",
			ErrNoEligibleCandidates,
			excluded,
			cause,
		)
	case "first":
		c := selCtx.CandidateModels[0]
		return s.noCandidateResult(c, "all_candidates_excluded_by_"+cause+":first"), nil
	default:
		c := s.cheapestCandidate(selCtx.CandidateModels, selCtx)
		return s.noCandidateResult(c, "all_candidates_excluded_by_"+cause+":cheapest"), nil
	}
}

func (s *MultiFactorSelector) cheapestCandidate(candidates []config.ModelRef, selCtx *SelectionContext) config.ModelRef {
	best := candidates[0]
	bestCost := math.Inf(1)
	for _, c := range candidates {
		cost := math.Inf(1)
		if params, ok := s.modelParams[c.Model]; ok {
			if estimate, available := estimatedRequestCost(params.Pricing, s.costContext(c.Model, selCtx)); available {
				cost = estimate
			}
		}
		if cost < bestCost {
			bestCost = cost
			best = c
		}
	}
	return best
}

// costContext uses the configured output forecast, bounded by executable
// capacity. It never makes the model's maximum output its expected output.
func (s *MultiFactorSelector) costContext(model string, ctx *SelectionContext) *SelectionContext {
	if ctx == nil || s.config.ExpectedOutputTokens == nil {
		return ctx
	}
	view := *ctx
	view.ExpectedOutputTokens = *s.config.ExpectedOutputTokens
	if ctx.ExpectedOutputTokens > 0 {
		view.ExpectedOutputTokens = min(view.ExpectedOutputTokens, ctx.ExpectedOutputTokens)
	}
	if demand, ok := ctx.CandidateDemands[model]; ok {
		view.InputTokens = demand.InputTokens
		if demand.MaxOutputTokens != nil {
			view.ExpectedOutputTokens = min(view.ExpectedOutputTokens, int(*demand.MaxOutputTokens))
		}
	}
	return &view
}

func estimatedRequestCost(pricing config.ModelPricing, selCtx *SelectionContext) (float64, bool) {
	if !modelPricingConfigured(pricing) {
		return 0, false
	}
	inputTokens, outputTokens := selectionTokenCounts(selCtx)
	if inputTokens+outputTokens > 0 {
		cost := (float64(inputTokens)*pricing.PromptPer1M +
			float64(outputTokens)*pricing.CompletionPer1M) / 1_000_000
		return cost, true
	}
	if pricing.PromptPer1M > 0 {
		return pricing.PromptPer1M, true
	}
	if pricing.CompletionPer1M > 0 {
		return pricing.CompletionPer1M, true
	}
	return 0, true
}

func effectiveCostPer1M(pricing config.ModelPricing, selCtx *SelectionContext) (float64, bool) {
	if !modelPricingConfigured(pricing) {
		return 0, false
	}
	inputTokens, outputTokens := selectionTokenCounts(selCtx)
	if total := inputTokens + outputTokens; total > 0 {
		rate := (float64(inputTokens)*pricing.PromptPer1M +
			float64(outputTokens)*pricing.CompletionPer1M) / float64(total)
		return rate, true
	}
	return estimatedRequestCost(pricing, nil)
}

func modelPricingConfigured(pricing config.ModelPricing) bool {
	return strings.TrimSpace(pricing.Currency) != "" || pricing.PromptPer1M != 0 ||
		pricing.CompletionPer1M != 0 || pricing.CachedInputPer1M != 0 || pricing.CacheWritePer1M != nil ||
		pricing.CacheWrite1hPer1M != nil
}

func selectionTokenCounts(selCtx *SelectionContext) (int, int) {
	if selCtx == nil {
		return 0, 0
	}
	return max(selCtx.InputTokens, 0), max(selCtx.ExpectedOutputTokens, 0)
}

func (s *MultiFactorSelector) noCandidateResult(c config.ModelRef, reason string) *SelectionResult {
	return &SelectionResult{
		EligibleModels:    []config.ModelRef{c},
		SelectedModel:     c.Model,
		SelectedCandidate: &c,
		LoRAName:          c.LoRAName,
		Score:             0,
		Confidence:        0.0,
		Method:            MethodMultiFactor,
		Tier:              TierSupported,
		Reasoning:         "multi_factor no-candidate policy: " + reason,
	}
}

type extrema struct {
	quality, latency, cost, load                                  float64
	kvPressure, headroom, queue, cacheAffinity                    float64
	hasQ, hasLat, hasCost, hasKV, hasHeadroom, hasQueue, hasCache bool
	// complete* report that every candidate carries the pressure observation.
	completeKV, completeHeadroom, completeQueue, completeCache bool
}

func signalExtrema(signals []signalSet) (mins, maxs extrema) {
	mins = extrema{quality: math.Inf(1), latency: math.Inf(1), cost: math.Inf(1), load: math.Inf(1),
		kvPressure: math.Inf(1), headroom: math.Inf(1), queue: math.Inf(1), cacheAffinity: math.Inf(1)}
	maxs = extrema{quality: math.Inf(-1), latency: math.Inf(-1), cost: math.Inf(-1), load: math.Inf(-1),
		kvPressure: math.Inf(-1), headroom: math.Inf(-1), queue: math.Inf(-1), cacheAffinity: math.Inf(-1)}
	for _, s := range signals {
		updateOptionalExtrema(&mins.quality, &maxs.quality, &mins.hasQ, &maxs.hasQ, s.quality, s.hasQ)
		updateOptionalExtrema(&mins.latency, &maxs.latency, &mins.hasLat, &maxs.hasLat, s.latency, s.hasLat)
		updateOptionalExtrema(&mins.cost, &maxs.cost, &mins.hasCost, &maxs.hasCost, s.cost, s.hasCost)
		updateOptionalExtrema(&mins.kvPressure, &maxs.kvPressure, &mins.hasKV, &maxs.hasKV, s.kvPressure, s.hasKV)
		updateOptionalExtrema(&mins.headroom, &maxs.headroom, &mins.hasHeadroom, &maxs.hasHeadroom, s.headroom, s.hasHeadroom)
		updateOptionalExtrema(&mins.queue, &maxs.queue, &mins.hasQueue, &maxs.hasQueue, s.queue, s.hasQueue)
		updateOptionalExtrema(&mins.cacheAffinity, &maxs.cacheAffinity, &mins.hasCache, &maxs.hasCache, s.cacheAffinity, s.hasCache)
		updateExtrema(&mins.load, &maxs.load, s.load)
	}
	maxs.completeKV = allSignals(signals, func(s signalSet) bool { return s.hasKV })
	maxs.completeHeadroom = allSignals(signals, func(s signalSet) bool { return s.hasHeadroom })
	maxs.completeQueue = allSignals(signals, func(s signalSet) bool { return s.hasQueue })
	maxs.completeCache = allSignals(signals, func(s signalSet) bool { return s.hasCache })
	return mins, maxs
}

func allSignals(signals []signalSet, has func(signalSet) bool) bool {
	for _, signal := range signals {
		if !has(signal) {
			return false
		}
	}
	return len(signals) > 0
}

// updateExtrema folds value v into mandatory (min, max) accumulators.
func updateExtrema(min, max *float64, v float64) {
	if v < *min {
		*min = v
	}
	if v > *max {
		*max = v
	}
}

// updateOptionalExtrema folds value v into (min, max) accumulators only when
// the signal is present (ok == true), and marks the accumulators as having
// observed at least one value via the corresponding hasMin / hasMax flags.
func updateOptionalExtrema(min, max *float64, hasMin, hasMax *bool, v float64, ok bool) {
	if !ok {
		return
	}
	*hasMin, *hasMax = true, true
	updateExtrema(min, max, v)
}

// scoreCandidate computes the weighted score. Each component is normalized to
// [0, 1] across the surviving candidate set. Latency / cost / load / kv /
// queue are inverted because lower-is-better; quality, headroom and cache
// affinity are direct. Pressure factors only score when every surviving
// candidate has the observation: comparing a measured pool with an unobserved
// one would reward missing evidence.
func (s *MultiFactorSelector) scoreCandidate(sig signalSet, mins, maxs extrema) float64 {
	w := s.config.Weights
	score := 0.0
	activeWeight := 0.0

	if w.Quality > 0 && maxs.hasQ && sig.hasQ {
		score += w.Quality * normalizeDirect(sig.quality, mins.quality, maxs.quality, sig.hasQ)
		activeWeight += w.Quality
	}
	if w.Latency > 0 && maxs.hasLat && sig.hasLat {
		score += w.Latency * normalizeInverted(sig.latency, mins.latency, maxs.latency, sig.hasLat)
		activeWeight += w.Latency
	}
	if w.Cost > 0 && maxs.hasCost && sig.hasCost {
		score += w.Cost * normalizeInverted(sig.cost, mins.cost, maxs.cost, sig.hasCost)
		activeWeight += w.Cost
	}
	if w.Load > 0 {
		score += w.Load * normalizeInverted(sig.load, mins.load, maxs.load, true)
		activeWeight += w.Load
	}
	if w.KVPressure > 0 && maxs.completeKV {
		score += w.KVPressure * normalizeInverted(sig.kvPressure, mins.kvPressure, maxs.kvPressure, sig.hasKV)
		activeWeight += w.KVPressure
	}
	if w.Headroom > 0 && maxs.completeHeadroom {
		score += w.Headroom * normalizeDirect(sig.headroom, mins.headroom, maxs.headroom, sig.hasHeadroom)
		activeWeight += w.Headroom
	}
	if w.Queue > 0 && maxs.completeQueue {
		score += w.Queue * normalizeInverted(sig.queue, mins.queue, maxs.queue, sig.hasQueue)
		activeWeight += w.Queue
	}
	if w.CacheAffinity > 0 && maxs.completeCache {
		score += w.CacheAffinity * normalizeDirect(sig.cacheAffinity, mins.cacheAffinity, maxs.cacheAffinity, sig.hasCache)
		activeWeight += w.CacheAffinity
	}
	if activeWeight == 0 {
		return 0
	}
	return score / activeWeight
}

// normalizeDirect maps [min, max] -> [0, 1] linearly. Missing observation
// yields 0 so signals without data don't dominate.
func normalizeDirect(v, min, max float64, ok bool) float64 {
	if !ok {
		return 0
	}
	if max-min <= 0 {
		return 0.5
	}
	return (v - min) / (max - min)
}

// normalizeInverted maps [min, max] -> [1, 0] linearly. Used for
// lower-is-better signals (latency, cost, load).
func normalizeInverted(v, min, max float64, ok bool) float64 {
	if !ok {
		return 0
	}
	if max-min <= 0 {
		return 0.5
	}
	return 1.0 - (v-min)/(max-min)
}

// normalizeWeights clamps negative weights to zero and rescales so the sum is
// 1. If all weights are zero, sets equal weights as a recoverable default
// on the four legacy factors; scheduling factors stay opt-in at zero.
func normalizeWeights(w *MultiFactorWeights) {
	weights := []*float64{&w.Quality, &w.Latency, &w.Cost, &w.Load, &w.KVPressure, &w.Headroom, &w.Queue, &w.CacheAffinity}
	for _, weight := range weights {
		if *weight < 0 {
			*weight = 0
		}
	}
	sum := 0.0
	for _, weight := range weights {
		sum += *weight
	}
	if sum <= 0 {
		w.Quality, w.Latency, w.Cost, w.Load = 0.25, 0.25, 0.25, 0.25
		return
	}
	for _, weight := range weights {
		*weight /= sum
	}
}
