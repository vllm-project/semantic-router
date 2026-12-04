package selection

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	_ "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics/vllmrouter"
)

type metricsSourceFunc func(context.Context) (runtimemetrics.Snapshot, error)

func (f metricsSourceFunc) Snapshot(ctx context.Context) (runtimemetrics.Snapshot, error) {
	return f(ctx)
}

func runtimeSelector(models map[string]runtimemetrics.Model) *MultiFactorSelector {
	cfg := DefaultMultiFactorConfig()
	cfg.Weights = MultiFactorWeights{Load: 1}
	cfg.RuntimeMetrics = metricsSourceFunc(func(context.Context) (runtimemetrics.Snapshot, error) {
		return runtimemetrics.Snapshot{ObservedAt: time.Now(), Models: models}, nil
	})
	selector := NewMultiFactorSelector(cfg)
	selector.getInflight = func(string) int { return 0 }
	return selector
}

func TestRuntimeMetricsKeepsImmediateLocalFeedbackWithoutDoubleCounting(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"a": {HealthyReplicas: 2, Inflight: 8, Load: 4},
		"b": {HealthyReplicas: 1, Inflight: 5, Load: 5},
	})
	localA := 6
	s.getInflight = func(model string) int {
		if model == "a" {
			return localA
		}
		return 0
	}
	input := &SelectionContext{CandidateModels: candidates("a", "b")}
	view, _, _, err := s.runtimeMetricsView(t.Context(), input)
	if err != nil || view.getInflight("a") != 8 || view.getLoad("a") != 4 {
		t.Fatalf("overlapping counters were added: %+v %v", view, err)
	}
	localA = 12
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "b" {
		t.Fatalf("new arrivals were invisible between refreshes: %+v %v", result, err)
	}
	// A captured request view remains internally consistent while another
	// request changes the process counter.
	if view.getInflight("a") != 8 || view.getLoad("a") != 4 {
		t.Fatal("local feedback changed an already captured selection view")
	}
}

func TestRuntimeMetricsAdapterChangesSelectionThroughHTTP(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[{"url":"a1","model_id":"a","worker_type":"regular","is_healthy":true,"load":12},{"url":"b1","model_id":"b","worker_type":"regular","is_healthy":true,"load":0}]}`)
	}))
	defer server.Close()
	cfg := DefaultMultiFactorConfig()
	cfg.Weights = MultiFactorWeights{Load: 1}
	baseline := buildMFSelector(cfg, nil, func(m string) int {
		if m == "b" {
			return 1
		}
		return 0
	}, nil, nil)
	input := &SelectionContext{CandidateModels: candidates("a", "b")}
	before, err := baseline.Select(t.Context(), input)
	if err != nil || before.SelectedModel != "a" {
		t.Fatalf("invalid baseline: %+v %v", before, err)
	}
	var registry runtimemetrics.Registry
	cfg.RuntimeMetrics = registry.Source(runtimemetrics.Options{Type: "vllm_router", Endpoint: server.URL})
	adapted := NewMultiFactorSelector(cfg)
	after, err := adapted.Select(t.Context(), input)
	if err != nil || after.SelectedModel != "b" || !strings.Contains(after.Reasoning, "runtime_metrics=external") {
		t.Fatalf("adaptation did not use fleet load: %+v %v", after, err)
	}
}

func TestRuntimeMetricsNormalizesReplicaLoadButSLOUsesTotal(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"a": {HealthyReplicas: 2, Inflight: 6, Load: 3}, "b": {HealthyReplicas: 1, Inflight: 4, Load: 4},
	})
	input := &SelectionContext{CandidateModels: candidates("a", "b")}
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "a" {
		t.Fatalf("replicas not normalized: %+v %v", result, err)
	}
	s.config.SLO.MaxInflight = 5
	result, err = s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "b" {
		t.Fatalf("inflight ceiling did not use fleet total: %+v %v", result, err)
	}
}

func TestRuntimeMetricsMapsAliasesWithoutChangingCandidateIdentity(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{"served": {HealthyReplicas: 2, Inflight: 4, Load: 2}})
	s.config.RuntimeModelIDs = map[string]string{"alias": "served"}
	input := &SelectionContext{CandidateModels: candidates("alias", "absent")}
	input.CandidateModels[0].ReasoningEffort = "low"
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedCandidate == nil || *result.SelectedCandidate != input.CandidateModels[0] {
		t.Fatalf("alias lost exact configured candidate: %+v %v", result, err)
	}
}

func TestRuntimeMetricsNeverResurrectsUnavailableCandidates(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{"a": {}, "b": {HealthyReplicas: 1}})
	input := &SelectionContext{CandidateModels: candidates("a", "b", "unregistered")}
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "b" || len(result.EligibleModels) != 1 {
		t.Fatalf("unavailable escaped filter: %+v %v", result, err)
	}
	if s.CandidateEligible(input, input.CandidateModels[0]) || s.CandidateEligible(input, input.CandidateModels[2]) {
		t.Fatal("later adaptation resurrected unavailable model")
	}
	for _, policy := range []string{"first", "cheapest", "fail"} {
		s.config.OnNoCandidates = policy
		_, err = s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("a")})
		if !errors.Is(err, ErrNoEligibleCandidates) {
			t.Fatalf("%s restored unhealthy model: %v", policy, err)
		}
	}
}

func TestRuntimeMetricsFailureIsExplicitAndDoesNotSwallowCancellation(t *testing.T) {
	s := runtimeSelector(nil)
	s.config.RuntimeMetrics = metricsSourceFunc(func(context.Context) (runtimemetrics.Snapshot, error) {
		return runtimemetrics.Snapshot{}, fmt.Errorf("offline")
	})
	input := &SelectionContext{CandidateModels: candidates("a")}
	if _, err := s.Select(t.Context(), input); err == nil {
		t.Fatal("default must fail on unknown fleet")
	}
	s.config.RuntimeMetricsOnError = "local"
	result, err := s.Select(t.Context(), input)
	if err != nil || !strings.Contains(result.Reasoning, "runtime_metrics=local:unavailable") {
		t.Fatalf("fallback not explicit: %+v %v", result, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := s.Select(ctx, input); err == nil {
		t.Fatal("canceled request used local fallback")
	}
}

func TestRuntimeMetricsPreservesQualityAndConcurrentSelectorState(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{"cheap": {HealthyReplicas: 2}, "quality": {HealthyReplicas: 1, Inflight: 5, Load: 5}})
	floor := 70.0
	s.config.QualityMinScore = &floor
	s.config.OnNoCandidates = "fail"
	s.InitializeFromConfig(map[string]config.ModelParams{"cheap": modelParamsWithTestQuality(.5), "quality": modelParamsWithTestQuality(.9)})
	input := &SelectionContext{CandidateModels: candidates("cheap", "quality")}
	var wg sync.WaitGroup
	for range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			result, err := s.Select(t.Context(), input)
			if err != nil || result.SelectedModel != "quality" {
				t.Errorf("load overrode quality floor: %+v %v", result, err)
			}
		}()
	}
	wg.Wait()
	if len(input.CandidateModels) != 2 || s.getLoad != nil {
		t.Fatal("request view mutated shared selector or input")
	}
}

func f64Ptr(v float64) *float64 { return &v }
func u64Ptr(v uint64) *uint64   { return &v }

func pressureSelector(weights MultiFactorWeights, models map[string]runtimemetrics.Model) *MultiFactorSelector {
	s := runtimeSelector(models)
	s.config.Weights = weights
	normalizeWeights(&s.config.Weights)
	return s
}

func TestPressureFactorsChangeSelectionIndependently(t *testing.T) {
	healthy := func(p runtimemetrics.Pressure) runtimemetrics.Model {
		return runtimemetrics.Model{HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: p}
	}
	models := map[string]runtimemetrics.Model{
		// Same request load; "tight" has a nearly full cache, a deep queue,
		// little headroom and a cold prefix cache. "roomy" is the opposite.
		"tight": healthy(runtimemetrics.Pressure{KVUsage: f64Ptr(0.97), HeadroomTokens: u64Ptr(200), QueuedRequests: u64Ptr(9), CachedPromptRatio: f64Ptr(0.1)}),
		"roomy": healthy(runtimemetrics.Pressure{KVUsage: f64Ptr(0.2), HeadroomTokens: u64Ptr(9000), QueuedRequests: u64Ptr(0), CachedPromptRatio: f64Ptr(0.8)}),
	}
	input := &SelectionContext{CandidateModels: candidates("tight", "roomy")}
	for name, weights := range map[string]MultiFactorWeights{
		"kv": {KVPressure: 1}, "headroom": {Headroom: 1}, "queue": {Queue: 1}, "cache": {CacheAffinity: 1},
	} {
		result, err := pressureSelector(weights, models).Select(t.Context(), input)
		if err != nil || result.SelectedModel != "roomy" {
			t.Errorf("%s factor did not steer selection: %+v %v", name, result, err)
		}
	}
	// With every pressure weight at zero the evidence is inert: equal load ties
	// exactly as it did before the adapter exposed pressure.
	result, err := pressureSelector(MultiFactorWeights{Load: 1}, models).Select(t.Context(), input)
	if err != nil || result.SelectedModel != "tight" {
		t.Fatalf("pressure evidence changed selection while every pressure weight was zero: %+v %v", result, err)
	}
}

func TestPressureFactorSkippedUnlessEveryCandidateIsObserved(t *testing.T) {
	models := map[string]runtimemetrics.Model{
		// "unobserved" has no scheduler. Scoring KV for "observed" alone would
		// reward missing evidence, so the factor must not participate.
		"observed":   {HealthyReplicas: 1, Inflight: 4, Load: 4, Pressure: runtimemetrics.Pressure{KVUsage: f64Ptr(0.99)}},
		"unobserved": {HealthyReplicas: 1, Inflight: 1, Load: 1},
	}
	s := pressureSelector(MultiFactorWeights{Load: 1, KVPressure: 1}, models)
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("observed", "unobserved")})
	if err != nil || result.SelectedModel != "unobserved" {
		t.Fatalf("partial KV coverage changed the load-only ranking: %+v %v", result, err)
	}
}

func TestPartialPressureCoverageCreatesNoPreference(t *testing.T) {
	// Missing pressure is unavailable, not zero: a model lacking evidence must
	// neither beat nor lose to a measured idle model because of the gap.
	models := map[string]runtimemetrics.Model{
		"idle":    {HealthyReplicas: 1, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(0)}},
		"unknown": {HealthyReplicas: 1},
	}
	s := pressureSelector(MultiFactorWeights{Queue: 1}, models)
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("idle", "unknown")})
	if err != nil {
		t.Fatal(err)
	}
	for _, row := range result.CandidateScores {
		if row.Score != 0 {
			t.Fatalf("a factor without full coverage still scored %s: %v", row.Candidate.Model, row.Score)
		}
	}
}
