package runtimemetrics

import (
	"slices"
	"testing"
	"time"
)

func TestDispatchMapperPoliciesAndInvariants(t *testing.T) {
	mapper := NewDispatchMapper(DispatchConfig{
		ModelIDs: map[string]string{
			"qwen-coder": "Qwen/Qwen2.5-Coder-32B-Instruct",
		},
		RouterPolicy:          RouterPolicyCacheAware,
		SessionAffinityHeader: "x-session-id",
		PrefixHashHeader:      "x-prefix-hash",
		TenantHeader:          "x-tenant-id",
		EmitAffinityHeaders:   true,
	})

	pool := &ModelPoolEvidence{
		ServedModelID:         "Qwen/Qwen2.5-Coder-32B-Instruct",
		TotalWorkers:          3,
		HealthyRegularWorkers: 2,
		OpenCircuitWorkers:    1,
	}

	plan, err := mapper.Plan(DispatchInput{
		LogicalModel:     "qwen-coder",
		PreviousModel:    "qwen-coder",
		DecisionName:     "code_route",
		SessionID:        "sess-777",
		UserID:           "user-42",
		TurnIndex:        3,
		ActiveToolLoop:   true,
		Switched:         false,
		SystemPrefixText: "You are a senior systems architect specializing in distributed routers.",
		Pool:             pool,
	})
	if err != nil {
		t.Fatalf("unexpected Plan error: %v", err)
	}
	if plan.LogicalModel != "qwen-coder" || plan.ServedModelID != "Qwen/Qwen2.5-Coder-32B-Instruct" || !plan.ModelIDMapped {
		t.Fatalf("unexpected model mapping: %+v", plan)
	}
	if plan.RouterPolicy != RouterPolicyCacheAware || plan.AffinityStrength != AffinityStrengthStrong {
		t.Fatalf("expected cache_aware / strong affinity, got %s / %s", plan.RouterPolicy, plan.AffinityStrength)
	}
	if !plan.ContinuityPreserved {
		t.Fatal("expected ContinuityPreserved=true on non-switched cache_aware session turn")
	}
	if plan.WorkerPinningAttempted {
		t.Fatal("hard invariant violated: WorkerPinningAttempted must always be false")
	}
	if plan.Headers["x-session-id"] == "" || plan.Headers["x-prefix-hash"] == "" {
		t.Fatalf("expected x-session-id and x-prefix-hash headers, got %+v", plan.Headers)
	}
	if !slices.Contains(plan.Notes, "pool_has_open_circuit_workers") {
		t.Fatalf("expected pool_has_open_circuit_workers note, got %+v", plan.Notes)
	}

	// Consistent hash policy emits tenant header too.
	chMapper := NewDispatchMapper(DispatchConfig{
		RouterPolicy:        RouterPolicyConsistentHash,
		EmitAffinityHeaders: true,
	})
	chPlan, err := chMapper.Plan(DispatchInput{
		LogicalModel: "model-x",
		SessionID:    "sess-1",
		UserID:       "tenant-9",
	})
	if err != nil {
		t.Fatalf("unexpected Plan error: %v", err)
	}
	if chPlan.Headers["x-tenant-id"] != "tenant-9" {
		t.Fatalf("expected x-tenant-id header for consistent_hash, got %+v", chPlan.Headers)
	}

	// Round-robin policy has stateless affinity and does not claim ContinuityPreserved.
	rrMapper := NewDispatchMapper(DispatchConfig{
		RouterPolicy:        RouterPolicyRoundRobin,
		EmitAffinityHeaders: true,
	})
	rrPlan, err := rrMapper.Plan(DispatchInput{
		LogicalModel:     "model-x",
		PreviousModel:    "model-x",
		SessionID:        "sess-1",
		SystemPrefixText: "prefix",
	})
	if err != nil {
		t.Fatalf("unexpected Plan error: %v", err)
	}
	if rrPlan.AffinityStrength != AffinityStrengthStateless || rrPlan.ContinuityPreserved {
		t.Fatalf("round_robin must not claim strong/preserved continuity: %+v", rrPlan)
	}

	// Disaggregated PD pool annotations.
	pdPool := &ModelPoolEvidence{
		ServedModelID: "pd-model",
		Disaggregated: &DisaggregatedPoolEvidence{
			Enabled:  true,
			Complete: true,
		},
	}
	pdPlan, err := mapper.Plan(DispatchInput{
		LogicalModel: "pd-model",
		SessionID:    "sess-pd",
		Pool:         pdPool,
	})
	if err != nil {
		t.Fatalf("unexpected PD Plan error: %v", err)
	}
	if !pdPlan.DisaggregatedPool || !pdPlan.DisaggregatedComplete || !slices.Contains(pdPlan.Notes, "disaggregated_pd_two_stage_routing") {
		t.Fatalf("unexpected PD plan diagnostics: %+v", pdPlan)
	}

	cloned := pdPlan.Clone()
	pdPlan.Notes[0] = "mutated"
	if cloned.Notes[0] == "mutated" {
		t.Fatal("DispatchPlan.Clone aliased Notes slice")
	}
}

func TestAblationStudySixConfigurationsAndWorkloads(t *testing.T) {
	now := time.Now().UTC()

	// Build a realistic multi-workload trace covering all 6 workload families.
	var turns []AblationTraceTurn

	// 1. Long-prefix multi-turn sessions where model-a is already warm and model-b has only a tiny static quality edge (0.81 vs 0.80) but high switch cold-prefill penalty.
	for s := 0; s < 4; s++ {
		sessID := "long-prefix-sess-" + string(rune('A'+s))
		for turnIdx := 0; turnIdx < 4; turnIdx++ {
			prev := ""
			if turnIdx > 0 {
				prev = "model-a"
			}
			turns = append(turns, AblationTraceTurn{
				TurnID:               sessID + "-t" + string(rune('0'+turnIdx)),
				SessionID:            sessID,
				TurnIndex:            turnIdx,
				Workload:             WorkloadLongPrefixMultiTurn,
				ActiveToolLoop:       turnIdx >= 1,
				PromptTokens:         6400,
				ExpectedOutputTokens: 200,
				CachedPrefixTokens:   5200,
				CacheWarmth:          0.88,
				PreviousModel:        prev,
				Candidates:           []string{"model-a", "model-b"},
				StaticQualityScores:  map[string]float64{"model-a": 0.80, "model-b": 0.81},
				CostPer1MTokens:      map[string]float64{"model-a": 4.0, "model-b": 4.2},
				Evidence: &ExecutionEvidence{
					ObservedAt: now,
					Pools: map[string]ModelPoolEvidence{
						"model-a": {
							ServedModelID:          "model-a",
							TotalWorkers:           2,
							HealthyRegularWorkers:  2,
							RegularInflight:        2,
							AverageRegularLoad:     1.0,
							MaxWaitingRequests:     u64p(0),
							WorstKVCacheUsage:      f64p(0.45),
							PoolPrefixCacheHitRate: f64p(0.82),
							RouterMetrics: &RouterPrometheusEvidence{
								TTFTSeconds: &HistogramSummary{SampleCount: 30, P95: f64p(0.18)},
							},
						},
						"model-b": {
							ServedModelID:          "model-b",
							TotalWorkers:           2,
							HealthyRegularWorkers:  2,
							RegularInflight:        4,
							AverageRegularLoad:     2.0,
							MaxWaitingRequests:     u64p(3),
							WorstKVCacheUsage:      f64p(0.78),
							PoolPrefixCacheHitRate: f64p(0.60),
							RouterMetrics: &RouterPrometheusEvidence{
								TTFTSeconds: &HistogramSummary{SampleCount: 30, P95: f64p(0.35)},
							},
						},
					},
				},
				RealizedOutcomes: map[string]RealizedTurnOutcome{
					"model-a": {
						TTFTMs:             165.0,
						TPOTMs:             10.5,
						E2EMs:              2265.0,
						QualityScore:       0.80,
						CachedPromptTokens: 5200,
						Succeeded:          true,
						SLOViolation:       false,
					},
					"model-b": {
						TTFTMs:             690.0, // Cold prefill + queue delay on switch
						TPOTMs:             12.0,
						E2EMs:              3090.0,
						QualityScore:       0.81,
						CachedPromptTokens: 5200,
						Succeeded:          true,
						SLOViolation:       true,
					},
				},
			})
		}
	}

	// 2. Bursty queue contention where static favorite model-b is saturated (queue=14, KV=0.96) and causes SLO violations unless runtime evidence routes to model-a.
	for i := 0; i < 6; i++ {
		turns = append(turns, AblationTraceTurn{
			TurnID:               "burst-" + string(rune('0'+i)),
			SessionID:            "",
			TurnIndex:            0,
			Workload:             WorkloadBurstyQueueContention,
			PromptTokens:         1500,
			ExpectedOutputTokens: 150,
			Candidates:           []string{"model-b", "model-a"},
			StaticQualityScores:  map[string]float64{"model-b": 0.85, "model-a": 0.82},
			CostPer1MTokens:      map[string]float64{"model-b": 5.0, "model-a": 4.5},
			Evidence: &ExecutionEvidence{
				ObservedAt: now,
				Pools: map[string]ModelPoolEvidence{
					"model-b": {
						ServedModelID:         "model-b",
						TotalWorkers:          2,
						HealthyRegularWorkers: 2,
						RegularInflight:       24,
						AverageRegularLoad:    12.0,
						MaxWaitingRequests:    u64p(14),
						WorstKVCacheUsage:     f64p(0.96),
						RouterMetrics: &RouterPrometheusEvidence{
							TTFTSeconds: &HistogramSummary{SampleCount: 30, P95: f64p(1.45)},
						},
					},
					"model-a": {
						ServedModelID:         "model-a",
						TotalWorkers:          2,
						HealthyRegularWorkers: 2,
						RegularInflight:       2,
						AverageRegularLoad:    1.0,
						MaxWaitingRequests:    u64p(0),
						WorstKVCacheUsage:     f64p(0.35),
						RouterMetrics: &RouterPrometheusEvidence{
							TTFTSeconds: &HistogramSummary{SampleCount: 30, P95: f64p(0.14)},
						},
					},
				},
			},
			RealizedOutcomes: map[string]RealizedTurnOutcome{
				"model-b": {
					TTFTMs:       1420.0,
					TPOTMs:       18.0,
					E2EMs:        4120.0,
					QualityScore: 0.85,
					Succeeded:    true,
					SLOViolation: true,
				},
				"model-a": {
					TTFTMs:       140.0,
					TPOTMs:       10.0,
					E2EMs:        1640.0,
					QualityScore: 0.82,
					Succeeded:    true,
					SLOViolation: false,
				},
			},
		})
	}

	manifest := CapabilityManifest{
		AdapterType:             "vllm_router",
		RouterPolicy:            "cache_aware",
		GetLoadsEnabled:         true,
		RouterPrometheusEnabled: true,
		FeedbackLoopEnabled:     true,
		GeneratedAt:             now,
	}

	report, err := RunAblationStudy(turns, manifest)
	if err != nil {
		t.Fatalf("RunAblationStudy failed: %v", err)
	}
	if len(report.Configurations) != 6 {
		t.Fatalf("expected 6 ablation configurations, got %d", len(report.Configurations))
	}
	for checkName, passed := range report.MonotonicityCheck {
		if !passed {
			t.Fatalf("monotonicity check %q failed; report=%+v", checkName, report.Configurations)
		}
	}

	c1 := report.Configurations[AblationStaticOrRandomBaseline]
	c5 := report.Configurations[AblationFullAdapterWithFeedbackCalibration]
	if c5.SLOViolationRate >= c1.SLOViolationRate {
		t.Fatalf("expected full adapter C5 SLO violation rate (%.2f) < baseline C1 (%.2f)",
			c5.SLOViolationRate, c1.SLOViolationRate)
	}
	if c5.TTFTP95Ms >= c1.TTFTP95Ms {
		t.Fatalf("expected full adapter C5 TTFT P95 (%.1fms) < baseline C1 (%.1fms)",
			c5.TTFTP95Ms, c1.TTFTP95Ms)
	}
}
