package selection

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	_ "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics/vllmrouter"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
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

func TestRuntimeMetricsKeepsHealthyPDPoolWithoutRegularLoad(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"pd":      {HealthyPool: true},
		"regular": {HealthyReplicas: 1, Load: 10},
	})
	input := &SelectionContext{CandidateModels: candidates("pd", "regular")}
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "pd" || !strings.Contains(result.Reasoning, "load=unknown_pd") {
		t.Fatalf("healthy PD pool was not retained without regular load ranking: %+v %v", result, err)
	}
}

func TestRuntimeMetricsPDPoolDisablesLexicographicLoadPriority(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"pd":      {HealthyPool: true},
		"regular": {HealthyReplicas: 1, Load: 5},
	})
	s.config.Objective = MultiFactorObjective{
		Strategy: config.MultiFactorObjectiveLexicographic,
		Priorities: []MultiFactorPriority{
			{Factor: config.MultiFactorFactorLoad},
			{Factor: config.MultiFactorFactorQuality},
		},
	}
	s.InitializeFromConfig(map[string]config.ModelParams{
		"pd":      modelParamsWithTestQuality(.2),
		"regular": modelParamsWithTestQuality(.9),
	})
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("pd", "regular")})
	if err != nil || result.SelectedModel != "regular" {
		t.Fatalf("unknown PD load overrode available quality: %+v %v", result, err)
	}
}

func TestRuntimeMetricsIgnoresLoadUnknownForRejectedPDPool(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"pd":   {HealthyPool: true, Pressure: runtimemetrics.Pressure{KVUsage: f64Ptr(0.99)}},
		"busy": {HealthyReplicas: 1, Load: 10},
		"idle": {HealthyReplicas: 1, Load: 0},
	})
	result, err := s.Select(t.Context(), &SelectionContext{
		CandidateModels: candidates("pd", "busy", "idle"),
		InputTokens:     512,
	})
	if err != nil || result.SelectedModel != "idle" || strings.Contains(result.Reasoning, "load=unknown_pd") {
		t.Fatalf("rejected PD load disabled regular load ranking: %+v %v", result, err)
	}
}

func TestRuntimeMetricsIgnoresLoadUnknownAfterQualityExclusion(t *testing.T) {
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"pd":   {HealthyPool: true},
		"busy": {HealthyReplicas: 1, Load: 10},
		"idle": {HealthyReplicas: 1, Load: 0},
	})
	s.config.Weights = MultiFactorWeights{Quality: 1, Load: 1}
	s.config.QualityIndex = testIntelligenceIndex
	s.config.QualityOnMissing = config.QualityEvidenceOnMissingExclude
	s.InitializeFromConfig(map[string]config.ModelParams{
		"busy": modelParamsWithTestQuality(.9),
		"idle": modelParamsWithTestQuality(.9),
	})
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("pd", "busy", "idle")})
	if err != nil || result.SelectedModel != "idle" || strings.Contains(result.Reasoning, "load=unknown_pd") {
		t.Fatalf("quality-excluded PD load disabled regular load ranking: %+v %v", result, err)
	}
}

func TestRuntimeMetricsFailureIsExplicitAndDoesNotSwallowCancellation(t *testing.T) {
	s := runtimeSelector(nil)
	s.config.RuntimeMetrics = metricsSourceFunc(func(context.Context) (runtimemetrics.Snapshot, error) {
		return runtimemetrics.Snapshot{}, fmt.Errorf("offline")
	})
	input := &SelectionContext{CandidateModels: candidates("a")}
	if _, err := s.Select(t.Context(), input); !errors.Is(err, ErrNoEligibleCandidates) {
		t.Fatalf("default must fail closed for routing, got %v", err)
	}
	s.config.RuntimeMetricsOnError = "local"
	result, err := s.Select(t.Context(), input)
	if err != nil || !strings.Contains(result.Reasoning, "runtime_metrics=local:unavailable") {
		t.Fatalf("fallback not explicit: %+v %v", result, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := s.Select(ctx, input); err == nil || errors.Is(err, ErrNoEligibleCandidates) {
		t.Fatalf("canceled request used local fallback or looked like policy denial: %v", err)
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

// Admit runs before estimates/utility: an infeasible pool is dropped, then
// utility ranks only the Admit survivors with applied candidate estimates.
func TestAdmitThenUtilityEstimatesCompose(t *testing.T) {
	healthy := func(inflight int, p runtimemetrics.Pressure) runtimemetrics.Model {
		return runtimemetrics.Model{HealthyReplicas: 1, Inflight: inflight, Load: float64(inflight), Pressure: p}
	}
	models := map[string]runtimemetrics.Model{
		"qwen": healthy(1, runtimemetrics.Pressure{KVUsage: f64Ptr(0.97), HeadroomTokens: u64Ptr(200)}),
		"tiny": healthy(1, runtimemetrics.Pressure{KVUsage: f64Ptr(0.2), HeadroomTokens: u64Ptr(9000)}),
	}
	recorder := &estimateRecorder{answers: map[string]CandidateAnswer{
		// Without Admit, high success probability would prefer qwen.
		"qwen/": {Status: selectiontrace.EstimateAvailable, SuccessProbability: .95, OutputLength: lengths(1, 0, 0, 0)},
		"tiny/": {Status: selectiontrace.EstimateAvailable, SuccessProbability: .4, OutputLength: lengths(1, 0, 0, 0)},
	}}
	cfg := DefaultMultiFactorConfig()
	cfg.Objective = MultiFactorObjective{Strategy: config.MultiFactorObjectiveUtility, ValuePerSuccess: .01}
	cfg.Estimates = recorder.estimates()
	cfg.Estimates.Mode = config.MultiFactorEstimatesModeApply
	cfg.RuntimeMetrics = metricsSourceFunc(func(context.Context) (runtimemetrics.Snapshot, error) {
		return runtimemetrics.Snapshot{ObservedAt: time.Now(), Models: models}, nil
	})
	selector := buildMFSelector(cfg, map[string]config.ModelParams{
		"qwen": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 2}},
		"tiny": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: .1, CompletionPer1M: .2}},
	}, func(string) int { return 0 }, nil, func(string, int) (float64, bool) { return 0, false })

	result, err := selector.Select(t.Context(), &SelectionContext{
		Query:                "If 3x + 7 = 22, what is x?",
		CandidateModels:      candidates("qwen", "tiny"),
		InputTokens:          400,
		ExpectedOutputTokens: 400,
	})
	if err != nil || result.SelectedModel != "tiny" {
		t.Fatalf("Admit survivor was not ranked by utility: %+v %v", result, err)
	}
	if !strings.Contains(result.Reasoning, "admit=") || !strings.Contains(result.Reasoning, "qwen=") {
		t.Fatalf("admit diagnostic missing after compose: %s", result.Reasoning)
	}
	if len(recorder.asked) != 1 || len(recorder.asked[0]) != 1 || recorder.asked[0][0].Model != "tiny" {
		t.Fatalf("estimates must run only on Admit survivors: %+v", recorder.asked)
	}
	estimates := result.MultiFactor.Estimates
	if estimates == nil || !estimates.Applied {
		t.Fatalf("utility estimates were not applied after Admit: %+v", estimates)
	}
}

func TestAdmitExcludesInfeasibleCapacityOnLargeRequests(t *testing.T) {
	healthy := func(p runtimemetrics.Pressure) runtimemetrics.Model {
		return runtimemetrics.Model{HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: p}
	}
	models := map[string]runtimemetrics.Model{
		"tight": healthy(runtimemetrics.Pressure{KVUsage: f64Ptr(0.97), HeadroomTokens: u64Ptr(200)}),
		"roomy": healthy(runtimemetrics.Pressure{KVUsage: f64Ptr(0.2), HeadroomTokens: u64Ptr(9000)}),
	}
	s := runtimeSelector(models)
	input := &SelectionContext{
		CandidateModels:      candidates("tight", "roomy"),
		InputTokens:          400,
		ExpectedOutputTokens: 400,
	}
	result, err := s.Select(t.Context(), input)
	if err != nil || result.SelectedModel != "roomy" {
		t.Fatalf("admit did not drop infeasible pool: %+v %v", result, err)
	}
	if !strings.Contains(result.Reasoning, "admit=") || !strings.Contains(result.Reasoning, "tight=") {
		t.Fatalf("admit diagnostic missing: %s", result.Reasoning)
	}
}

func TestAdmitDoesNotPunishUnknownOrShortRequests(t *testing.T) {
	models := map[string]runtimemetrics.Model{
		// "observed" is near full KV but the request is short, so Admit is Unknown.
		"observed":   {HealthyReplicas: 1, Inflight: 4, Load: 4, Pressure: runtimemetrics.Pressure{KVUsage: f64Ptr(0.99)}},
		"unobserved": {HealthyReplicas: 1, Inflight: 1, Load: 1},
	}
	s := runtimeSelector(models)
	result, err := s.Select(t.Context(), &SelectionContext{
		CandidateModels: candidates("observed", "unobserved"),
		InputTokens:     32,
	})
	if err != nil || result.SelectedModel != "unobserved" {
		t.Fatalf("short/unknown path should stay load-only: %+v %v", result, err)
	}
}

func TestAdmitQueueHotspotIsRelative(t *testing.T) {
	models := map[string]runtimemetrics.Model{
		"hot":  {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(10), KVUsage: f64Ptr(0.1), HeadroomTokens: u64Ptr(8000)}},
		"cool": {HealthyReplicas: 1, Inflight: 2, Load: 2, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(1), KVUsage: f64Ptr(0.1), HeadroomTokens: u64Ptr(8000)}},
	}
	s := runtimeSelector(models)
	result, err := s.Select(t.Context(), &SelectionContext{
		CandidateModels:      candidates("hot", "cool"),
		InputTokens:          300,
		ExpectedOutputTokens: 300,
	})
	if err != nil || result.SelectedModel != "cool" {
		t.Fatalf("relative queue hotspot was not excluded: %+v %v", result, err)
	}
}

func TestAdmitQueueOncePerServedPool(t *testing.T) {
	pool := func(queue *uint64, load int) runtimemetrics.Model {
		return runtimemetrics.Model{
			HealthyReplicas: 1, Inflight: load, Load: float64(load),
			Pressure: runtimemetrics.Pressure{QueuedRequests: queue},
		}
	}
	s := runtimeSelector(map[string]runtimemetrics.Model{
		"A": pool(u64Ptr(12), 16), "B": pool(u64Ptr(7), 17),
		"C": pool(u64Ptr(3), 18), "D": pool(u64Ptr(1), 19),
		"missing": pool(nil, 20), "equal": pool(u64Ptr(12), 21),
		"idle": pool(u64Ptr(0), 22),
	})
	s.config.RuntimeModelIDs = map[string]string{"aliasA": "A", "aliasD": "D"}
	a, b, c, d := effortRef("A", "low"), effortRef("B", "low"), effortRef("C", "low"), effortRef("D", "low")
	highA, highD := effortRef("A", "high"), effortRef("D", "high")
	aliasA, aliasD := effortRef("aliasA", "high"), effortRef("aliasD", "high")
	missing, equal, idle := effortRef("missing", ""), effortRef("equal", ""), effortRef("idle", "")

	// The four pools have median queue 5. Counting A twice would admit A,
	// while counting D twice would exclude B. Load favors the first survivor.
	for _, tc := range []struct {
		name string
		refs []config.ModelRef
		want []config.ModelRef
	}{
		{"baseline", []config.ModelRef{a, b, c, d}, []config.ModelRef{b, c, d}},
		{"hot effort", []config.ModelRef{a, b, c, d, highA}, []config.ModelRef{b, c, d}},
		{"cool effort", []config.ModelRef{a, b, c, d, highD}, []config.ModelRef{b, c, d, highD}},
		{"cool alias", []config.ModelRef{a, b, c, aliasD, d}, []config.ModelRef{b, c, aliasD, d}},
		{"hot alias and no peer queue", []config.ModelRef{aliasA, missing, a}, []config.ModelRef{missing}},
		{"equal depths in distinct pools", []config.ModelRef{a, equal}, []config.ModelRef{a, equal}},
		// B's depth of 7 is below the absolute threshold, but hot against an idle peer.
		{"missing peer queue", []config.ModelRef{b, missing}, []config.ModelRef{b, missing}},
		{"observed zero", []config.ModelRef{b, idle}, []config.ModelRef{idle}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := s.Select(t.Context(), &SelectionContext{CandidateModels: tc.refs, InputTokens: 1024})
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got.EligibleModels, tc.want) {
				t.Errorf("eligible %v, want %v", got.EligibleModels, tc.want)
			}
			if got.SelectedModel != tc.want[0].Model {
				t.Errorf("selected %s, want %s", got.SelectedModel, tc.want[0].Model)
			}
		})
	}
}

func TestPressureWeightsAreIgnoredByScoring(t *testing.T) {
	models := map[string]runtimemetrics.Model{
		"tight": {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{KVUsage: f64Ptr(0.97), HeadroomTokens: u64Ptr(200)}},
		"roomy": {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{KVUsage: f64Ptr(0.2), HeadroomTokens: u64Ptr(9000)}},
	}
	s := runtimeSelector(models)
	s.config.Weights = MultiFactorWeights{KVPressure: 1, Headroom: 1, Queue: 1, CacheAffinity: 1}
	normalizeWeights(&s.config.Weights)
	if s.config.Weights.KVPressure != 0 || s.config.Weights.Load != 0.25 {
		t.Fatalf("compat pressure weights were not zeroed: %+v", s.config.Weights)
	}
	// Short demand keeps both candidates; equal load falls through to first.
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("tight", "roomy"), InputTokens: 16})
	if err != nil || result.SelectedModel != "tight" {
		t.Fatalf("zeroed pressure weights still steered ranking: %+v %v", result, err)
	}
}

func TestAdmitQueueHotAppliesWhenCapacityUnknown(t *testing.T) {
	models := map[string]runtimemetrics.Model{
		"hot":  {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(10)}},
		"cool": {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(1)}},
	}
	s := runtimeSelector(models)
	s.config.Weights = MultiFactorWeights{Load: 1}
	normalizeWeights(&s.config.Weights)
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("hot", "cool"), InputTokens: 16})
	if err != nil || result.SelectedModel != "cool" {
		t.Fatalf("queue hotspot should exclude even without KV/large demand: %+v %v", result, err)
	}
}

func TestAdmitQueueHotWorksWhenPeerDiagnosticsMissing(t *testing.T) {
	// Only the hot pool exposed a queue; peers timed out. Unobserved peers are
	// omitted from relativity, so absolute depth still refuses a deep queue.
	models := map[string]runtimemetrics.Model{
		"hot":  {HealthyReplicas: 1, Inflight: 1, Load: 1, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(12)}},
		"cool": {HealthyReplicas: 1, Inflight: 2, Load: 2},
	}
	s := runtimeSelector(models)
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("hot", "cool"), InputTokens: 16})
	if err != nil || result.SelectedModel != "cool" {
		t.Fatalf("missing peer queue disabled admission: %+v %v", result, err)
	}
}

func TestAdmitDoesNotInventIdleQueueForUnobservedPeers(t *testing.T) {
	// A moderate observed queue must not look relatively hot only because
	// unobserved peers were padded as zero.
	models := map[string]runtimemetrics.Model{
		"observed":   {HealthyReplicas: 1, Inflight: 2, Load: 2, Pressure: runtimemetrics.Pressure{QueuedRequests: u64Ptr(4)}},
		"unobserved": {HealthyReplicas: 1, Inflight: 1, Load: 1},
	}
	s := runtimeSelector(models)
	result, err := s.Select(t.Context(), &SelectionContext{CandidateModels: candidates("observed", "unobserved"), InputTokens: 16})
	if err != nil || result.SelectedModel != "unobserved" {
		t.Fatalf("unobserved peer invented idle and displaced load ranking: %+v %v", result, err)
	}
	if strings.Contains(result.Reasoning, "excluded=[observed=queue]") {
		t.Fatalf("moderate queue was treated as a hotspot against padded zeros: %s", result.Reasoning)
	}
}
