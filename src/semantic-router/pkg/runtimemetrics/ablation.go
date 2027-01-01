package runtimemetrics

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

// AblationConfigurationID names the six canonical evaluation configurations
// required by Issue #7989 Scope 9 and Experimental Protocol Section D.
type AblationConfigurationID string

const (
	// AblationStaticOrRandomBaseline uses static or random selection without
	// vLLM Router execution evidence or session policy.
	AblationStaticOrRandomBaseline AblationConfigurationID = "config_1_static_or_random_baseline"
	// AblationSessionAwareWithoutRouterEvidence enables session_aware without
	// vLLM Router runtime execution evidence.
	AblationSessionAwareWithoutRouterEvidence AblationConfigurationID = "config_2_session_aware_no_router_evidence"
	// AblationRouterEvidenceWithoutSwitchAccounting enables vLLM Router
	// execution evidence (workers/get_loads/metrics) without switch-lifecycle
	// cost accounting.
	AblationRouterEvidenceWithoutSwitchAccounting AblationConfigurationID = "config_3_router_evidence_no_switch_accounting"
	// AblationFullAdapterWithoutFeedbackCalibration enables vLLM Router
	// execution evidence and switch-aware accounting without online/offline
	// feedback residual calibration.
	AblationFullAdapterWithoutFeedbackCalibration AblationConfigurationID = "config_4_full_adapter_no_feedback_calibration"
	// AblationFullAdapterWithFeedbackCalibration enables the full SR-only
	// vLLM Router adapter with execution evidence, switch-lifecycle accounting,
	// and feedback calibration.
	AblationFullAdapterWithFeedbackCalibration AblationConfigurationID = "config_5_full_adapter_with_feedback_calibration"
	// AblationFullAdapterWithOptionalWorkerScrape adds optional direct vLLM
	// worker /metrics scraping on top of Configuration 5.
	AblationFullAdapterWithOptionalWorkerScrape AblationConfigurationID = "config_6_full_adapter_with_optional_worker_scrape"
)

// AllAblationConfigurations returns the ordered list of all six canonical
// ablation configurations.
func AllAblationConfigurations() []AblationConfigurationID {
	return []AblationConfigurationID{
		AblationStaticOrRandomBaseline,
		AblationSessionAwareWithoutRouterEvidence,
		AblationRouterEvidenceWithoutSwitchAccounting,
		AblationFullAdapterWithoutFeedbackCalibration,
		AblationFullAdapterWithFeedbackCalibration,
		AblationFullAdapterWithOptionalWorkerScrape,
	}
}

// WorkloadFamily classifies benchmark workload traces for stratified evaluation.
type WorkloadFamily string

const (
	WorkloadShortSingleTurn           WorkloadFamily = "short_single_turn"
	WorkloadLongPrefixMultiTurn       WorkloadFamily = "long_prefix_multi_turn"
	WorkloadMultiStepToolLoop         WorkloadFamily = "multi_step_tool_loop"
	WorkloadBurstyQueueContention     WorkloadFamily = "bursty_queue_contention"
	WorkloadWorkerDegradationRecovery WorkloadFamily = "worker_degradation_recovery"
	WorkloadPDPoolImbalance           WorkloadFamily = "pd_pool_imbalance"
)

// AblationSpec defines the feature toggles for one ablation configuration.
type AblationSpec struct {
	ID                        AblationConfigurationID `json:"id"`
	UseRuntimeEvidence        bool                    `json:"use_runtime_evidence"`
	UseSessionContinuity      bool                    `json:"use_session_continuity"`
	UseSwitchLifecycleCost    bool                    `json:"use_switch_lifecycle_cost"`
	UseFeedbackCalibration    bool                    `json:"use_feedback_calibration"`
	UseOptionalWorkerScrape   bool                    `json:"use_optional_worker_scrape"`
	MaxTTFTMs                 float64                 `json:"max_ttft_ms,omitempty"`
	MaxTPOTMs                 float64                 `json:"max_tpot_ms,omitempty"`
	SwitchAdvantageThreshold  float64                 `json:"switch_advantage_threshold"`
}

// SpecForAblation returns the canonical AblationSpec for a configuration ID.
func SpecForAblation(id AblationConfigurationID) AblationSpec {
	switch id {
	case AblationStaticOrRandomBaseline:
		return AblationSpec{
			ID:                       id,
			SwitchAdvantageThreshold: 0.0,
		}
	case AblationSessionAwareWithoutRouterEvidence:
		return AblationSpec{
			ID:                       id,
			UseSessionContinuity:     true,
			SwitchAdvantageThreshold: 0.08,
		}
	case AblationRouterEvidenceWithoutSwitchAccounting:
		return AblationSpec{
			ID:                       id,
			UseRuntimeEvidence:       true,
			SwitchAdvantageThreshold: 0.02,
		}
	case AblationFullAdapterWithoutFeedbackCalibration:
		return AblationSpec{
			ID:                       id,
			UseRuntimeEvidence:       true,
			UseSessionContinuity:     true,
			UseSwitchLifecycleCost:   true,
			SwitchAdvantageThreshold: 0.06,
		}
	case AblationFullAdapterWithFeedbackCalibration:
		return AblationSpec{
			ID:                       id,
			UseRuntimeEvidence:       true,
			UseSessionContinuity:     true,
			UseSwitchLifecycleCost:   true,
			UseFeedbackCalibration:   true,
			SwitchAdvantageThreshold: 0.06,
		}
	case AblationFullAdapterWithOptionalWorkerScrape:
		return AblationSpec{
			ID:                       id,
			UseRuntimeEvidence:       true,
			UseSessionContinuity:     true,
			UseSwitchLifecycleCost:   true,
			UseFeedbackCalibration:   true,
			UseOptionalWorkerScrape:  true,
			SwitchAdvantageThreshold: 0.06,
		}
	default:
		return AblationSpec{ID: id}
	}
}

// AblationTraceTurn describes one request turn in an evaluation trace.
type AblationTraceTurn struct {
	TurnID               string                        `json:"turn_id"`
	SessionID            string                        `json:"session_id"`
	TurnIndex            int                           `json:"turn_index"`
	Workload             WorkloadFamily                `json:"workload"`
	ActiveToolLoop       bool                          `json:"active_tool_loop,omitempty"`
	PromptTokens         int                           `json:"prompt_tokens"`
	ExpectedOutputTokens int                           `json:"expected_output_tokens"`
	CachedPrefixTokens   int                           `json:"cached_prefix_tokens,omitempty"`
	CacheWarmth          float64                       `json:"cache_warmth,omitempty"`
	PreviousModel        string                        `json:"previous_model,omitempty"`
	Candidates           []string                      `json:"candidates"`
	StaticQualityScores  map[string]float64            `json:"static_quality_scores"`
	CostPer1MTokens      map[string]float64            `json:"cost_per_1m_tokens"`
	Evidence             *ExecutionEvidence            `json:"evidence,omitempty"`
	RealizedOutcomes     map[string]RealizedTurnOutcome `json:"realized_outcomes"`
}

// RealizedTurnOutcome holds the ground-truth execution outcome if a candidate
// is chosen on a trace turn, allowing deterministic counterfactual replay.
type RealizedTurnOutcome struct {
	TTFTMs             float64 `json:"ttft_ms"`
	TPOTMs             float64 `json:"tpot_ms"`
	E2EMs              float64 `json:"e2e_ms"`
	QualityScore       float64 `json:"quality_score"`
	CachedPromptTokens int     `json:"cached_prompt_tokens"`
	Succeeded          bool    `json:"succeeded"`
	SLOViolation       bool    `json:"slo_violation"`
}

// AblationMetrics summarizes primary and secondary metrics for one configuration
// across a workload trace.
type AblationMetrics struct {
	Configuration            AblationConfigurationID `json:"configuration"`
	TotalTurns               int                     `json:"total_turns"`
	MeanQuality              float64                 `json:"mean_quality"`
	QualityAdjustedCost      float64                 `json:"quality_adjusted_cost"`
	TotalCost                float64                 `json:"total_cost"`
	TTFTP50Ms                float64                 `json:"ttft_p50_ms"`
	TTFTP95Ms                float64                 `json:"ttft_p95_ms"`
	TTFTP99Ms                float64                 `json:"ttft_p99_ms"`
	E2EP50Ms                 float64                 `json:"e2e_p50_ms"`
	E2EP95Ms                 float64                 `json:"e2e_p95_ms"`
	E2EP99Ms                 float64                 `json:"e2e_p99_ms"`
	SLOViolationRate         float64                 `json:"slo_violation_rate"`
	UnnecessarySwitchRate    float64                 `json:"unnecessary_switch_rate"`
	BeneficialSwitchRate     float64                 `json:"beneficial_switch_rate"`
	SwitchCount              int                     `json:"switch_count"`
	SwitchRegretMs           float64                 `json:"switch_regret_ms"`
	PrefixReusePreservation  float64                 `json:"prefix_reuse_preservation"`
	TTFTPredictionMAEMs      float64                 `json:"ttft_prediction_mae_ms"`
	E2EPredictionMAEMs       float64                 `json:"e2e_prediction_mae_ms"`
	RoutingOverheadUsPerTurn float64                 `json:"routing_overhead_us_per_turn"`
}

// AblationComparisonReport contains the complete 6-way ablation study output,
// per-workload stratification, and capability manifest.
type AblationComparisonReport struct {
	GeneratedAt       time.Time                                           `json:"generated_at"`
	Manifest          CapabilityManifest                                  `json:"manifest"`
	Configurations    map[AblationConfigurationID]AblationMetrics         `json:"configurations"`
	ByWorkload        map[WorkloadFamily]map[AblationConfigurationID]AblationMetrics `json:"by_workload,omitempty"`
	MonotonicityCheck map[string]bool                                     `json:"monotonicity_check"`
}

// RunAblationStudy evaluates all six canonical configurations across the
// provided trace turns and produces an auditable AblationComparisonReport.
func RunAblationStudy(turns []AblationTraceTurn, manifest CapabilityManifest) (*AblationComparisonReport, error) {
	if len(turns) == 0 {
		return nil, fmt.Errorf("ablation study requires at least one trace turn")
	}
	report := &AblationComparisonReport{
		GeneratedAt:       time.Now(),
		Manifest:          manifest,
		Configurations:    make(map[AblationConfigurationID]AblationMetrics, 6),
		ByWorkload:        make(map[WorkloadFamily]map[AblationConfigurationID]AblationMetrics),
		MonotonicityCheck: make(map[string]bool),
	}

	workloadTurns := make(map[WorkloadFamily][]AblationTraceTurn)
	for _, turn := range turns {
		wf := turn.Workload
		if wf == "" {
			wf = WorkloadShortSingleTurn
		}
		workloadTurns[wf] = append(workloadTurns[wf], turn)
	}

	for _, cfgID := range AllAblationConfigurations() {
		spec := SpecForAblation(cfgID)
		metrics := evaluateAblationSpec(spec, turns)
		report.Configurations[cfgID] = metrics

		for wf, wfSlice := range workloadTurns {
			if report.ByWorkload[wf] == nil {
				report.ByWorkload[wf] = make(map[AblationConfigurationID]AblationMetrics)
			}
			report.ByWorkload[wf][cfgID] = evaluateAblationSpec(spec, wfSlice)
		}
	}

	c1 := report.Configurations[AblationStaticOrRandomBaseline]
	c3 := report.Configurations[AblationRouterEvidenceWithoutSwitchAccounting]
	c4 := report.Configurations[AblationFullAdapterWithoutFeedbackCalibration]
	c5 := report.Configurations[AblationFullAdapterWithFeedbackCalibration]

	report.MonotonicityCheck["router_evidence_reduces_slo_violations_vs_baseline"] = c3.SLOViolationRate <= c1.SLOViolationRate
	report.MonotonicityCheck["switch_accounting_reduces_unnecessary_switches_vs_no_switch"] = c4.UnnecessarySwitchRate <= c3.UnnecessarySwitchRate
	report.MonotonicityCheck["feedback_calibration_improves_ttft_mae_vs_uncalibrated"] = c5.TTFTPredictionMAEMs <= c4.TTFTPredictionMAEMs

	return report, nil
}

func evaluateAblationSpec(spec AblationSpec, turns []AblationTraceTurn) AblationMetrics {
	estimator := NewEstimator(DefaultEstimatorConfig())
	feedback := NewFeedbackObserver(DefaultFeedbackConfig())

	sessionCurrent := make(map[string]string)
	var ttftSamples, e2eSamples []float64
	var totalQuality, totalCost, totalRegretMs, totalTTFTAbsErr, totalE2EAbsErr float64
	var sloViolations, switches, unnecessarySwitches, beneficialSwitches, multiTurnCount int
	var totalPromptTokens, totalPreservedCachedTokens int

	startTime := time.Now()

	for _, turn := range turns {
		prevModel := strings.TrimSpace(turn.PreviousModel)
		if prevFromSession, ok := sessionCurrent[turn.SessionID]; ok && prevFromSession != "" {
			prevModel = prevFromSession
		}
		isMultiTurn := prevModel != ""
		if isMultiTurn {
			multiTurnCount++
		}

		chosen, predTTFT, predE2E := chooseCandidateForAblation(spec, turn, prevModel, estimator, feedback)
		outcome, ok := turn.RealizedOutcomes[chosen]
		if !ok && len(turn.Candidates) > 0 {
			outcome = turn.RealizedOutcomes[turn.Candidates[0]]
		}

		ttftSamples = append(ttftSamples, outcome.TTFTMs)
		e2eSamples = append(e2eSamples, outcome.E2EMs)
		totalQuality += outcome.QualityScore

		rate := turn.CostPer1MTokens[chosen]
		turnTokens := float64(turn.PromptTokens + turn.ExpectedOutputTokens)
		cached := outcome.CachedPromptTokens
		if isMultiTurn && chosen != prevModel {
			// Switching models forfeits the previous model's session prefix cache.
			cached = int(float64(cached) * 0.15)
		}
		billableTokens := math.Max(turnTokens-0.75*float64(cached), 1.0)
		totalCost += (billableTokens / 1_000_000.0) * rate

		totalPromptTokens += max(turn.PromptTokens, 1)
		totalPreservedCachedTokens += cached

		if outcome.SLOViolation || (spec.MaxTTFTMs > 0 && outcome.TTFTMs > spec.MaxTTFTMs) {
			sloViolations++
		}

		if predTTFT > 0 {
			totalTTFTAbsErr += math.Abs(outcome.TTFTMs - predTTFT)
		}
		if predE2E > 0 {
			totalE2EAbsErr += math.Abs(outcome.E2EMs - predE2E)
		}

		if isMultiTurn && chosen != prevModel {
			switches++
			stayOutcome, hasStay := turn.RealizedOutcomes[prevModel]
			if hasStay {
				qualityGain := outcome.QualityScore - stayOutcome.QualityScore
				latencyGainMs := stayOutcome.TTFTMs - outcome.TTFTMs
				if qualityGain <= 0.02 && latencyGainMs < 50.0 {
					unnecessarySwitches++
					totalRegretMs += math.Max(outcome.TTFTMs-stayOutcome.TTFTMs, 0)
				} else {
					beneficialSwitches++
				}
			}
		}

		if turn.SessionID != "" {
			sessionCurrent[turn.SessionID] = chosen
		}

		if spec.UseFeedbackCalibration {
			ttftSec := outcome.TTFTMs / 1000.0
			tpotSec := outcome.TPOTMs / 1000.0
			e2eSec := outcome.E2EMs / 1000.0
			pTTFT := predTTFT
			pE2E := predE2E
			feedback.Record(FeedbackEvent{
				SessionID:                  turn.SessionID,
				LogicalModel:               chosen,
				ServedModel:                chosen,
				PreviousModel:              prevModel,
				Switched:                   isMultiTurn && chosen != prevModel,
				PromptTokens:               turn.PromptTokens,
				CachedPromptTokens:         cached,
				CachedPromptTokensReported: true,
				CompletionTokens:           turn.ExpectedOutputTokens,
				TTFTSeconds:                &ttftSec,
				TPOTSeconds:                &tpotSec,
				E2ESeconds:                 &e2eSec,
				PredictedTTFTMs:            &pTTFT,
				PredictedCompletionMs:      &pE2E,
				Succeeded:                  outcome.Succeeded,
				CompletedAt:                time.Now(),
			})
		}
	}

	elapsedUs := float64(time.Since(startTime).Microseconds())
	n := len(turns)
	slices.Sort(ttftSamples)
	slices.Sort(e2eSamples)

	meanQuality := totalQuality / float64(n)
	qac := 0.0
	if totalCost > 0 {
		qac = meanQuality / totalCost
	}
	unnecessaryRate := 0.0
	beneficialRate := 0.0
	if multiTurnCount > 0 {
		unnecessaryRate = float64(unnecessarySwitches) / float64(multiTurnCount)
		beneficialRate = float64(beneficialSwitches) / float64(multiTurnCount)
	}
	prefixPreservation := 0.0
	if totalPromptTokens > 0 {
		prefixPreservation = clampFloat(float64(totalPreservedCachedTokens)/float64(totalPromptTokens), 0, 1)
	}

	return AblationMetrics{
		Configuration:            spec.ID,
		TotalTurns:               n,
		MeanQuality:              meanQuality,
		QualityAdjustedCost:      qac,
		TotalCost:                totalCost,
		TTFTP50Ms:                sortedQuantile(ttftSamples, 0.50),
		TTFTP95Ms:                sortedQuantile(ttftSamples, 0.95),
		TTFTP99Ms:                sortedQuantile(ttftSamples, 0.99),
		E2EP50Ms:                 sortedQuantile(e2eSamples, 0.50),
		E2EP95Ms:                 sortedQuantile(e2eSamples, 0.95),
		E2EP99Ms:                 sortedQuantile(e2eSamples, 0.99),
		SLOViolationRate:         float64(sloViolations) / float64(n),
		UnnecessarySwitchRate:    unnecessaryRate,
		BeneficialSwitchRate:     beneficialRate,
		SwitchCount:              switches,
		SwitchRegretMs:           totalRegretMs / float64(math.Max(float64(multiTurnCount), 1)),
		PrefixReusePreservation:  prefixPreservation,
		TTFTPredictionMAEMs:      totalTTFTAbsErr / float64(n),
		E2EPredictionMAEMs:       totalE2EAbsErr / float64(n),
		RoutingOverheadUsPerTurn: elapsedUs / float64(n),
	}
}

func chooseCandidateForAblation(
	spec AblationSpec,
	turn AblationTraceTurn,
	prevModel string,
	estimator *Estimator,
	feedback *FeedbackObserver,
) (string, float64, float64) {
	if len(turn.Candidates) == 0 {
		return "", 0, 0
	}
	bestModel := turn.Candidates[0]
	bestScore := math.Inf(-1)
	var bestPredTTFT, bestPredE2E float64

	for _, candidate := range turn.Candidates {
		quality := turn.StaticQualityScores[candidate]
		costRate := turn.CostPer1MTokens[candidate]
		costScore := 1.0 - clampFloat(costRate/30.0, 0, 1)

		score := 0.65*quality + 0.35*costScore
		predTTFT := 120.0 + float64(turn.PromptTokens)*0.08
		predE2E := predTTFT + float64(turn.ExpectedOutputTokens)*12.0

		var pool *ModelPoolEvidence
		if spec.UseRuntimeEvidence && turn.Evidence != nil {
			if p, ok := turn.Evidence.Pools[candidate]; ok {
				if !spec.UseOptionalWorkerScrape {
					// Strip worker-direct Prometheus fields when worker scrape is off in ablation.
					stripped := p.Clone()
					for i := range stripped.Workers {
						stripped.Workers[i].TTFTSeconds = nil
						stripped.Workers[i].TPOTSeconds = nil
					}
					pool = &stripped
				} else {
					pool = &p
				}
			}
		}

		var fbSummary *ModelFeedbackSummary
		if spec.UseFeedbackCalibration {
			if s, ok := feedback.Summary(candidate, nil); ok {
				fbSummary = &s
			}
		}

		if spec.UseRuntimeEvidence || spec.UseFeedbackCalibration {
			est := estimator.Estimate(EstimationInput{
				LogicalModel:         candidate,
				ServedModel:          candidate,
				PreviousModel:        prevModel,
				SessionID:            turn.SessionID,
				TurnIndex:            turn.TurnIndex,
				ActiveToolLoop:       turn.ActiveToolLoop,
				PromptTokens:         turn.PromptTokens,
				ExpectedOutputTokens: turn.ExpectedOutputTokens,
				CachedPrefixTokens:   turn.CachedPrefixTokens,
				CacheWarmth:          turn.CacheWarmth,
				CacheWarmthKnown:     turn.CacheWarmth > 0,
				MaxTTFTMs:            spec.MaxTTFTMs,
				MaxTPOTMs:            spec.MaxTPOTMs,
				Pool:                 pool,
				Feedback:             fbSummary,
			})
			if est.ExpectedTTFTMs != nil {
				predTTFT = *est.ExpectedTTFTMs
			}
			if est.ExpectedCompletionMs != nil {
				predE2E = *est.ExpectedCompletionMs
			}
			latUtility := 1.0 - clampFloat(predTTFT/2500.0, 0, 1)
			riskPenalty := 0.35 * est.CompositeRiskScore
			score = 0.45*quality + 0.30*latUtility + 0.25*costScore - riskPenalty
			if pool != nil && !pool.IsServingCapable() {
				score -= 10.0
			}

			if spec.UseSwitchLifecycleCost && est.SwitchingCost != nil && est.SwitchingCost.IsSwitch {
				score -= 0.35 * est.SwitchingCost.NormalizedSwitchPenalty
			}
		}

		if spec.UseSessionContinuity && prevModel != "" {
			if candidate == prevModel {
				score += spec.SwitchAdvantageThreshold
				if turn.ActiveToolLoop {
					score += 0.15
				}
				if !spec.UseSwitchLifecycleCost && turn.CacheWarmth > 0 {
					score += 0.12 * turn.CacheWarmth
				}
			} else if !spec.UseSwitchLifecycleCost && turn.CacheWarmth > 0 {
				score -= 0.12 * turn.CacheWarmth
			}
		}

		if score > bestScore {
			bestScore = score
			bestModel = candidate
			bestPredTTFT = predTTFT
			bestPredE2E = predE2E
		}
	}

	return bestModel, bestPredTTFT, bestPredE2E
}
