package runtimemetrics

import (
	"math"
	"strings"
	"testing"
	"time"
)

func f64p(v float64) *float64 { return &v }
func u64p(v uint64) *uint64   { return &v }
func intp(v int) *int         { return &v }
func boolp(v bool) *bool      { return &v }

func TestFieldProvenanceFreshAtAndClone(t *testing.T) {
	now := time.Now().UTC()
	obsAt := now.Add(-2 * time.Second)
	p := FieldProvenance{
		Source:         ProvenanceGetLoads,
		State:          SupportAvailable,
		ObservedAt:     &obsAt,
		StaleThreshold: 5,
		Confidence:     f64p(0.92),
	}.FreshAt(now, 5*time.Second)

	if p.ObservedAt == nil || !p.ObservedAt.Equal(obsAt) {
		t.Fatalf("expected ObservedAt=%v, got %+v", obsAt, p.ObservedAt)
	}
	if p.AgeSeconds == nil || *p.AgeSeconds < 1.5 {
		t.Fatalf("expected AgeSeconds >= 1.5, got %+v", p.AgeSeconds)
	}
	if p.State != SupportAvailable {
		t.Fatalf("expected fresh state SupportAvailable, got %q", p.State)
	}

	cloned := p.Clone()
	*p.Confidence = 0.10
	*p.AgeSeconds = 99.0
	if *cloned.Confidence != 0.92 || *cloned.AgeSeconds == 99.0 {
		t.Fatalf("Clone aliased internal pointers: %+v", cloned)
	}

	staleAt := now.Add(-15 * time.Second)
	staleP := FieldProvenance{
		Source:     ProvenanceRouterPrometheus,
		State:      SupportAvailable,
		ObservedAt: &staleAt,
		Confidence: f64p(0.80),
	}.FreshAt(now, 5*time.Second)
	if staleP.State != SupportStale {
		t.Fatalf("expected SupportStale when age exceeds threshold, got %q", staleP.State)
	}
	if staleP.Reason != "observation_expired" {
		t.Fatalf("unexpected stale reason: %q", staleP.Reason)
	}
}

func TestHistogramSummaryValidAndClone(t *testing.T) {
	var nilHist *HistogramSummary
	if nilHist.Valid() {
		t.Fatal("nil HistogramSummary must not be valid")
	}
	if nilHist.Clone() != nil {
		t.Fatal("nil HistogramSummary Clone must return nil")
	}

	emptyHist := &HistogramSummary{SampleCount: 0}
	if emptyHist.Valid() {
		t.Fatal("zero-sample HistogramSummary must not be valid")
	}

	negHist := &HistogramSummary{SampleCount: 10, P50: f64p(-0.1)}
	if negHist.Valid() {
		t.Fatal("negative quantile HistogramSummary must not be valid")
	}

	nanHist := &HistogramSummary{SampleCount: 10, P95: f64p(math.NaN())}
	if nanHist.Valid() {
		t.Fatal("NaN quantile HistogramSummary must not be valid")
	}

	validHist := &HistogramSummary{
		SampleCount: 42,
		SampleRate:  f64p(4.2),
		Mean:        f64p(0.50),
		P50:         f64p(0.42),
		P90:         f64p(0.78),
		P95:         f64p(0.95),
		P99:         f64p(1.30),
	}
	if !validHist.Valid() {
		t.Fatal("expected valid HistogramSummary")
	}

	cloned := validHist.Clone()
	*validHist.P95 = 9.99
	if *cloned.P95 != 0.95 {
		t.Fatalf("HistogramSummary.Clone aliased P95: %v", *cloned.P95)
	}
}

func TestWorkerEvidenceEligibleForRouting(t *testing.T) {
	cases := []struct {
		name   string
		worker WorkerEvidence
		want   bool
	}{
		{
			name: "healthy regular closed circuit",
			worker: WorkerEvidence{
				WorkerID:         "w1",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(true),
				AcceptingNewWork: true,
				CircuitState:     CircuitStateClosed,
			},
			want: true,
		},
		{
			name: "healthy half-open circuit",
			worker: WorkerEvidence{
				WorkerID:         "w2",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(true),
				AcceptingNewWork: true,
				CircuitState:     CircuitStateHalfOpen,
			},
			want: true,
		},
		{
			name: "open circuit excluded",
			worker: WorkerEvidence{
				WorkerID:         "w3",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(true),
				AcceptingNewWork: true,
				CircuitState:     CircuitStateOpen,
			},
			want: false,
		},
		{
			name: "draining worker excluded",
			worker: WorkerEvidence{
				WorkerID:         "w4",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(true),
				Draining:         true,
				AcceptingNewWork: true,
				CircuitState:     CircuitStateClosed,
			},
			want: false,
		},
		{
			name: "not accepting new excluded",
			worker: WorkerEvidence{
				WorkerID:         "w5",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(true),
				AcceptingNewWork: false,
				CircuitState:     CircuitStateClosed,
			},
			want: false,
		},
		{
			name: "unhealthy excluded",
			worker: WorkerEvidence{
				WorkerID:         "w6",
				ModelID:          "qwen-7b",
				WorkerType:       WorkerTypeRegular,
				Healthy:          boolp(false),
				AcceptingNewWork: true,
				CircuitState:     CircuitStateClosed,
			},
			want: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.worker.EligibleForRouting(); got != tc.want {
				t.Fatalf("EligibleForRouting() = %v, want %v", got, tc.want)
			}
			cloned := tc.worker.Clone()
			if cloned.EligibleForRouting() != tc.want {
				t.Fatalf("cloned EligibleForRouting() = %v, want %v", cloned.EligibleForRouting(), tc.want)
			}
		})
	}
}

func TestModelPoolEvidenceServingAndEffectiveSignals(t *testing.T) {
	now := time.Now().UTC()
	pool := ModelPoolEvidence{
		ServedModelID:          "llama-70b",
		TotalWorkers:           3,
		HealthyRegularWorkers:  2,
		OpenCircuitWorkers:     1,
		RegularInflight:        14,
		AverageRegularLoad:     7.0,
		MaxWorkerLoad:          intp(9),
		MinWorkerLoad:          intp(5),
		LoadImbalanceRatio:     f64p(9.0 / 7.0),
		TotalRunningRequests:   u64p(12),
		TotalWaitingRequests:   u64p(5),
		MaxWaitingRequests:     u64p(4),
		WorstKVCacheUsage:      f64p(0.84),
		MeanKVCacheUsage:       f64p(0.71),
		PoolPrefixCacheHitRate: f64p(0.62),
		RouterMetrics: &RouterPrometheusEvidence{
			QueuedRequests: f64p(6.0),
			TTFTSeconds:    &HistogramSummary{SampleCount: 25, P95: f64p(0.48)},
			PolicyDistribution: map[string]float64{
				"cache_aware": 100,
			},
		},
		Workers: []WorkerEvidence{
			{
				WorkerID:          "w1",
				ModelID:           "llama-70b",
				WorkerType:        WorkerTypeRegular,
				Healthy:           boolp(true),
				AcceptingNewWork:  true,
				CircuitState:      CircuitStateClosed,
				RunningRequests:   u64p(7),
				WaitingRequests:   u64p(4),
				KVCacheUsageRatio: f64p(0.84),
				Labels:            map[string]string{"zone": "us-east-1a"},
			},
		},
		SurfaceProvenance: map[Provenance]FieldProvenance{
			ProvenanceWorkers: {
				Source:     ProvenanceWorkers,
				State:      SupportAvailable,
				ObservedAt: &now,
			},
		},
	}

	if err := ValidatePoolEvidence(pool); err != nil {
		t.Fatalf("unexpected validation error: %v", err)
	}
	if !pool.IsServingCapable() {
		t.Fatal("expected regular healthy pool to be serving capable")
	}

	qDepth, qProv, qOK := pool.EffectiveQueueDepth()
	if !qOK || qDepth != 6 || qProv != ProvenanceRouterPrometheus {
		t.Fatalf("expected EffectiveQueueDepth=6 from RouterPrometheus, got (%d, %s, %v)", qDepth, qProv, qOK)
	}

	kv, kvProv, kvOK := pool.EffectiveKVUsage()
	if !kvOK || kv != 0.84 || kvProv != ProvenanceGetLoads {
		t.Fatalf("expected EffectiveKVUsage=0.84 from GetLoads, got (%v, %s, %v)", kv, kvProv, kvOK)
	}

	cloned := pool.Clone()
	*pool.WorstKVCacheUsage = 0.11
	pool.Workers[0].Labels["zone"] = "mutated"
	if *cloned.WorstKVCacheUsage != 0.84 || cloned.Workers[0].Labels["zone"] != "us-east-1a" {
		t.Fatalf("ModelPoolEvidence.Clone aliased fields: %+v", cloned)
	}

	reduced := ReducePoolToModel(cloned, Model{})
	if reduced.HealthyReplicas != 2 || reduced.Inflight != 14 || reduced.Load != 7.0 {
		t.Fatalf("unexpected reduced Model: %+v", reduced)
	}
	if reduced.Pressure.KVUsage == nil || *reduced.Pressure.KVUsage != 0.84 {
		t.Fatalf("expected reduced KVUsage=0.84, got %+v", reduced.Pressure.KVUsage)
	}
	if reduced.Pressure.QueuedRequests == nil || *reduced.Pressure.QueuedRequests != 6 {
		t.Fatalf("expected reduced QueuedRequests=6, got %+v", reduced.Pressure.QueuedRequests)
	}
	if reduced.Pressure.CachedPromptRatio == nil || *reduced.Pressure.CachedPromptRatio != 0.62 {
		t.Fatalf("expected reduced CachedPromptRatio=0.62, got %+v", reduced.Pressure.CachedPromptRatio)
	}
}

func TestDisaggregatedPoolEvidenceAndValidation(t *testing.T) {
	pdPool := ModelPoolEvidence{
		ServedModelID:         "deepseek-r1-pd",
		TotalWorkers:          4,
		HealthyRegularWorkers: 0,
		Disaggregated: &DisaggregatedPoolEvidence{
			Enabled:  true,
			Complete: true,
			Prefill: &DisaggregatedStageEvidence{
				Stage:             WorkerTypePrefill,
				TotalWorkers:      2,
				HealthyWorkers:    2,
				WaitingRequests:   u64p(7),
				WorstKVUsageRatio: f64p(0.76),
			},
			Decode: &DisaggregatedStageEvidence{
				Stage:             WorkerTypeDecode,
				TotalWorkers:      2,
				HealthyWorkers:    2,
				WaitingRequests:   u64p(3),
				WorstKVUsageRatio: f64p(0.89),
			},
			BootstrapOverheadMs: f64p(18.0),
			KVTransferLatencyMs: f64p(12.0),
		},
	}

	if !pdPool.IsServingCapable() {
		t.Fatal("complete PD pool must be serving capable even with 0 regular workers")
	}
	q, _, ok := pdPool.EffectiveQueueDepth()
	if !ok || q != 7 {
		t.Fatalf("expected PD queue depth 7 from prefill stage, got %d (%v)", q, ok)
	}
	kv, _, ok := pdPool.EffectiveKVUsage()
	if !ok || kv != 0.89 {
		t.Fatalf("expected PD worst KV usage 0.89 from decode stage, got %v (%v)", kv, ok)
	}

	reduced := ReducePoolToModel(pdPool, Model{})
	if !reduced.HealthyPool || reduced.HealthyReplicas != 0 {
		t.Fatalf("expected PD pool to set HealthyPool=true and HealthyReplicas=0, got %+v", reduced)
	}

	// Incomplete PD pool is not serving capable.
	incompletePD := pdPool.Clone()
	incompletePD.Disaggregated.Complete = false
	incompletePD.Disaggregated.DegradedReason = "decode_stage_empty"
	if incompletePD.IsServingCapable() {
		t.Fatal("incomplete PD pool must not be serving capable")
	}

	// Validation error cases.
	if err := ValidatePoolEvidence(ModelPoolEvidence{}); err == nil {
		t.Fatal("expected error for empty ServedModelID")
	}
	if err := ValidatePoolEvidence(ModelPoolEvidence{ServedModelID: "m", HealthyRegularWorkers: -1}); err == nil {
		t.Fatal("expected error for negative worker count")
	}
	if err := ValidatePoolEvidence(ModelPoolEvidence{ServedModelID: "m", WorstKVCacheUsage: f64p(1.5)}); err == nil {
		t.Fatal("expected error for out-of-range WorstKVCacheUsage")
	}
}

func TestExecutionEvidencePoolForModelAndClone(t *testing.T) {
	ev := &ExecutionEvidence{
		ObservedAt: time.Now().UTC(),
		Pools: map[string]ModelPoolEvidence{
			"Qwen/Qwen2.5-72B-Instruct": {
				ServedModelID:         "Qwen/Qwen2.5-72B-Instruct",
				TotalWorkers:          2,
				HealthyRegularWorkers: 2,
			},
		},
		Manifest: CapabilityManifest{
			AdapterType:             "vllm_router",
			RouterPolicy:            "cache_aware",
			GetLoadsEnabled:         true,
			RouterPrometheusEnabled: true,
			Surfaces: map[Provenance]SurfaceStatus{
				ProvenanceWorkers: {Surface: ProvenanceWorkers, State: SupportAvailable, HealthyCount: 1},
			},
			DegradedCapabilities: []string{"worker_prometheus_disabled"},
		},
	}

	modelIDs := map[string]string{
		"qwen-72b": "Qwen/Qwen2.5-72B-Instruct",
	}
	pool, served, ok := ev.PoolForModel("qwen-72b", modelIDs)
	if !ok || served != "Qwen/Qwen2.5-72B-Instruct" || pool.HealthyRegularWorkers != 2 {
		t.Fatalf("PoolForModel failed: ok=%v served=%q pool=%+v", ok, served, pool)
	}
	if _, _, ok := ev.PoolForModel("missing-model", modelIDs); ok {
		t.Fatal("expected false for missing model")
	}

	cloned := ev.Clone()
	ev.Manifest.DegradedCapabilities[0] = "changed"
	if strings.Contains(cloned.Manifest.DegradedCapabilities[0], "changed") {
		t.Fatalf("ExecutionEvidence.Clone aliased manifest slice: %+v", cloned.Manifest)
	}
}
