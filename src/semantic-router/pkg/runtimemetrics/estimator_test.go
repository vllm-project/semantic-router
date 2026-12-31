package runtimemetrics

import (
	"math"
	"testing"
	"time"
)

func TestEstimatorStayVsSwitchAndNonDoubleCounting(t *testing.T) {
	est := NewEstimator(DefaultEstimatorConfig())
	now := time.Now().UTC()

	poolStay := &ModelPoolEvidence{
		ServedModelID:          "qwen-72b",
		TotalWorkers:           2,
		HealthyRegularWorkers:  2,
		RegularInflight:        2,
		AverageRegularLoad:     1.0,
		TotalWaitingRequests:   u64p(0),
		MaxWaitingRequests:     u64p(0),
		WorstKVCacheUsage:      f64p(0.45),
		PoolPrefixCacheHitRate: f64p(0.75),
		RouterMetrics: &RouterPrometheusEvidence{
			TTFTSeconds: &HistogramSummary{SampleCount: 40, P95: f64p(0.18)},
			TPOTSeconds: &HistogramSummary{SampleCount: 40, P95: f64p(0.011)},
		},
	}

	poolSwitch := &ModelPoolEvidence{
		ServedModelID:          "llama-70b",
		TotalWorkers:           2,
		HealthyRegularWorkers:  2,
		RegularInflight:        6,
		AverageRegularLoad:     3.0,
		TotalWaitingRequests:   u64p(5),
		MaxWaitingRequests:     u64p(3),
		WorstKVCacheUsage:      f64p(0.88),
		PoolPrefixCacheHitRate: f64p(0.70), // High aggregate pool cache hit rate, but cold for THIS switched session!
		RouterMetrics: &RouterPrometheusEvidence{
			TTFTSeconds: &HistogramSummary{SampleCount: 40, P95: f64p(0.32)},
			TPOTSeconds: &HistogramSummary{SampleCount: 40, P95: f64p(0.014)},
		},
	}

	stayEst := est.Estimate(EstimationInput{
		LogicalModel:         "qwen-72b",
		ServedModel:          "qwen-72b",
		PreviousModel:        "qwen-72b",
		SessionID:            "sess-101",
		TurnIndex:            4,
		ActiveToolLoop:       true,
		PromptTokens:         6000,
		ExpectedOutputTokens: 256,
		CachedPrefixTokens:   5000,
		CacheWarmth:          0.88,
		CacheWarmthKnown:     true,
		MaxTTFTMs:            600.0,
		MaxTPOTMs:            25.0,
		Pool:                 poolStay,
		ObservedAt:           now,
	})

	switchEst := est.Estimate(EstimationInput{
		LogicalModel:         "llama-70b",
		ServedModel:          "llama-70b",
		PreviousModel:        "qwen-72b",
		SessionID:            "sess-101",
		TurnIndex:            4,
		ActiveToolLoop:       true,
		HasNonPortableState:  true,
		PromptTokens:         6000,
		ExpectedOutputTokens: 256,
		CachedPrefixTokens:   5000,
		CacheWarmth:          0.88,
		CacheWarmthKnown:     true,
		MaxTTFTMs:            600.0,
		MaxTPOTMs:            25.0,
		Pool:                 poolSwitch,
		ObservedAt:           now,
	})

	if stayEst.EffectivePrefixReuseRatio == nil || switchEst.EffectivePrefixReuseRatio == nil {
		t.Fatal("expected EffectivePrefixReuseRatio on both stay and switch estimates")
	}
	// Crucial invariant: switch candidate must NOT fabricate high per-request cache reuse from pool's 0.70 aggregate counter.
	if *switchEst.EffectivePrefixReuseRatio >= 0.25 {
		t.Fatalf("switch candidate fabricated high prefix reuse %.2f from aggregate pool counter", *switchEst.EffectivePrefixReuseRatio)
	}
	if *stayEst.EffectivePrefixReuseRatio <= 0.70 {
		t.Fatalf("stay candidate failed to preserve warm session prefix reuse: %.2f", *stayEst.EffectivePrefixReuseRatio)
	}

	if stayEst.ExpectedTTFTMs == nil || switchEst.ExpectedTTFTMs == nil {
		t.Fatal("expected ExpectedTTFTMs on both estimates")
	}
	if *switchEst.ExpectedTTFTMs <= *stayEst.ExpectedTTFTMs+150.0 {
		t.Fatalf("expected switch TTFT (%.1fms) >> stay TTFT (%.1fms)", *switchEst.ExpectedTTFTMs, *stayEst.ExpectedTTFTMs)
	}

	if stayEst.SwitchingCost == nil || stayEst.SwitchingCost.IsSwitch {
		t.Fatalf("expected stay SwitchingCost.IsSwitch=false, got %+v", stayEst.SwitchingCost)
	}
	if switchEst.SwitchingCost == nil || !switchEst.SwitchingCost.IsSwitch {
		t.Fatalf("expected switch SwitchingCost.IsSwitch=true, got %+v", switchEst.SwitchingCost)
	}
	sc := switchEst.SwitchingCost
	if sc.EstimatedLostCachedTokens <= 3000 {
		t.Fatalf("expected substantial lost cached tokens on 6k prompt switch, got %d", sc.EstimatedLostCachedTokens)
	}
	if sc.ColdPrefillLatencyMs <= 0 || sc.QueueContentionPenaltyMs <= 0 || sc.ContextTransferOverheadMs <= 0 {
		t.Fatalf("expected positive switch lifecycle cost components: %+v", sc)
	}
	// NonCacheExecutionPenalty must be strictly smaller than NormalizedSwitchPenalty because cold-prefill cache loss is excluded to prevent double-counting.
	if sc.NonCacheExecutionPenalty <= 0 || sc.NonCacheExecutionPenalty >= sc.NormalizedSwitchPenalty {
		t.Fatalf("expected 0 < NonCacheExecutionPenalty (%.3f) < NormalizedSwitchPenalty (%.3f)",
			sc.NonCacheExecutionPenalty, sc.NormalizedSwitchPenalty)
	}
}

func TestEstimatorDisaggregatedPoolAndUnavailableFallback(t *testing.T) {
	est := NewEstimator(DefaultEstimatorConfig())

	// 1. No evidence at all -> SupportUnavailable.
	unavail := est.Estimate(EstimationInput{
		LogicalModel:         "ghost-model",
		PromptTokens:         1024,
		ExpectedOutputTokens: 128,
	})
	if unavail.State != SupportUnavailable || unavail.ExpectedTTFTMs != nil {
		t.Fatalf("expected SupportUnavailable with nil TTFT when no evidence exists, got %+v", unavail)
	}

	// 2. Complete PD disaggregated pool.
	completePD := &ModelPoolEvidence{
		ServedModelID: "deepseek-pd",
		TotalWorkers:  4,
		Disaggregated: &DisaggregatedPoolEvidence{
			Enabled:  true,
			Complete: true,
			Prefill: &DisaggregatedStageEvidence{
				Stage:             WorkerTypePrefill,
				TotalWorkers:      2,
				HealthyWorkers:    2,
				WaitingRequests:   u64p(1),
				WorstKVUsageRatio: f64p(0.55),
			},
			Decode: &DisaggregatedStageEvidence{
				Stage:             WorkerTypeDecode,
				TotalWorkers:      2,
				HealthyWorkers:    2,
				WaitingRequests:   u64p(1),
				WorstKVUsageRatio: f64p(0.60),
			},
			BootstrapOverheadMs: f64p(20.0),
			KVTransferLatencyMs: f64p(15.0),
		},
	}
	pdEst := est.Estimate(EstimationInput{
		LogicalModel:         "deepseek-pd",
		PromptTokens:         2048,
		ExpectedOutputTokens: 256,
		Pool:                 completePD,
	})
	if pdEst.State != SupportAvailable || pdEst.ExpectedTTFTMs == nil || *pdEst.ExpectedTTFTMs <= 35.0 {
		t.Fatalf("expected valid PD estimate including bootstrap+transfer overhead, got %+v", pdEst)
	}

	// 3. Incomplete PD pool -> CircuitBreakRisk near 1.0.
	incompletePD := completePD.Clone()
	incompletePD.Disaggregated.Complete = false
	incompleteEst := est.Estimate(EstimationInput{
		LogicalModel:         "deepseek-pd",
		PromptTokens:         2048,
		ExpectedOutputTokens: 256,
		Pool:                 &incompletePD,
	})
	if incompleteEst.CircuitBreakRisk < 0.90 {
		t.Fatalf("expected high CircuitBreakRisk for incomplete PD pool, got %.2f", incompleteEst.CircuitBreakRisk)
	}
}

func TestEstimatorFeedbackResidualCalibrationImprovesAccuracy(t *testing.T) {
	est := NewEstimator(DefaultEstimatorConfig())
	pool := &ModelPoolEvidence{
		ServedModelID:         "calibrated-model",
		TotalWorkers:          2,
		HealthyRegularWorkers: 2,
		WorstKVCacheUsage:     f64p(0.40),
	}

	uncalibrated := est.Estimate(EstimationInput{
		LogicalModel:         "calibrated-model",
		PromptTokens:         1000,
		ExpectedOutputTokens: 100,
		Pool:                 pool,
	})

	fb := &ModelFeedbackSummary{
		ServedModel:        "calibrated-model",
		TotalRequests:      25,
		SuccessfulRequests: 25,
		PrefillMsPerToken:  0.05,
		DecodeMsPerToken:   9.5,
		BaseOverheadMs:     20.0,
		EWMA_TTFTMs:        f64p(85.0),
		EWMA_TPOTMs:        f64p(9.5),
		TTFTResidual: ResidualSummary{
			Samples:          25,
			ScaleCorrection:  1.15,
			AdditiveOffsetMs: 12.0,
			UncertaintyScore: 0.12,
		},
		CompletionResidual: ResidualSummary{
			Samples:          25,
			ScaleCorrection:  1.10,
			AdditiveOffsetMs: 25.0,
			UncertaintyScore: 0.14,
		},
	}

	calibrated := est.Estimate(EstimationInput{
		LogicalModel:         "calibrated-model",
		PromptTokens:         1000,
		ExpectedOutputTokens: 100,
		Pool:                 pool,
		Feedback:             fb,
	})

	if !calibrated.CalibrationApplied {
		t.Fatal("expected CalibrationApplied=true when feedback residual has sufficient samples")
	}
	if calibrated.Confidence <= uncalibrated.Confidence {
		t.Fatalf("expected calibrated confidence (%.2f) > uncalibrated confidence (%.2f)",
			calibrated.Confidence, uncalibrated.Confidence)
	}
	if math.IsNaN(*calibrated.ExpectedTTFTMs) || *calibrated.ExpectedTTFTMs <= 0 {
		t.Fatalf("invalid calibrated ExpectedTTFTMs: %v", *calibrated.ExpectedTTFTMs)
	}
}
