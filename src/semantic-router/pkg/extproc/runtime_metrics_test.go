package extproc

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func TestDecisionMultiFactorWiresRuntimeMetrics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[{"url":"a","model_id":"a","worker_type":"regular","is_healthy":false,"load":0},{"url":"b","model_id":"b","worker_type":"regular","is_healthy":true,"load":3}]}`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	cfg := &config.MultiFactorSelectionConfig{RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "vllm_router", Endpoint: server.URL}}
	selector := router.newDecisionMultiFactorSelector(cfg)
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "a"}, {Model: "b"}}})
	if err != nil || result.SelectedModel != "b" || !strings.Contains(result.Reasoning, "runtime_metrics=external") {
		t.Fatalf("runtime wiring: %+v %v", result, err)
	}
	if router.runtimeMetricsSource(*cfg.RuntimeMetrics) != router.runtimeMetricsSource(*cfg.RuntimeMetrics) {
		t.Fatal("per-request selectors do not share cache")
	}
}

func TestDecisionMultiFactorKeepsHealthyPDPool(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[
			{"url":"prefill","model_id":"m","worker_type":"prefill","is_healthy":true,"load":0},
			{"url":"decode","model_id":"m","worker_type":"decode","is_healthy":true,"load":0}
		]}`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	cfg := &config.MultiFactorSelectionConfig{RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "vllm_router", Endpoint: server.URL}}
	selector := router.newDecisionMultiFactorSelector(cfg)
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "m"}}})
	if err != nil || result.SelectedModel != "m" || !strings.Contains(result.Reasoning, "load=unknown_pd") {
		t.Fatalf("healthy PD pool was rejected by runtime metrics: %+v %v", result, err)
	}
}

func TestExtProcRuntimeMetricsFeedbackDispatchHeadersAndReplayDiagnostics(t *testing.T) {
	tr := true
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/workers":
			_, _ = fmt.Fprint(w, `{"workers":[
				{"id":"w1","url":"http://w1:8000","model_id":"Qwen/Qwen2.5-72B","worker_type":"regular","is_healthy":true,"load":2}
			]}`)
		case "/get_loads":
			_, _ = fmt.Fprint(w, `{"loads":[
				{"worker_url":"http://w1:8000","model_id":"Qwen/Qwen2.5-72B","worker_type":"regular","is_healthy":true,"load":2,"running_requests":2,"waiting_requests":0,"kv_cache_usage":0.42,"prefix_cache_hit_ratio":0.78}
			]}`)
		case "/metrics":
			_, _ = fmt.Fprint(w, `
vllm_router_active_requests{model="Qwen/Qwen2.5-72B"} 2
vllm_router_queued_requests{model="Qwen/Qwen2.5-72B"} 0
vllm_router_time_to_first_token_seconds_bucket{model="Qwen/Qwen2.5-72B",le="0.2"} 20
vllm_router_time_to_first_token_seconds_bucket{model="Qwen/Qwen2.5-72B",le="+Inf"} 20
vllm_router_time_to_first_token_seconds_sum{model="Qwen/Qwen2.5-72B"} 3.2
vllm_router_time_to_first_token_seconds_count{model="Qwen/Qwen2.5-72B"} 20
`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	rmCfg := &config.RuntimeMetricsConfig{
		Type:                  "vllm_router",
		Endpoint:              server.URL,
		ModelIDs:              map[string]string{"qwen-72b": "Qwen/Qwen2.5-72B"},
		RouterPolicy:          "cache_aware",
		ScrapeLoads:           &tr,
		ScrapePrometheus:      &tr,
		FeedbackEnabled:       &tr,
		EmitAffinityHeaders:   &tr,
		SessionAffinityHeader: "x-session-id",
		PrefixHashHeader:      "x-prefix-hash",
	}
	mfCfg := &config.MultiFactorSelectionConfig{
		RuntimeMetrics: rmCfg,
	}
	decision := &config.Decision{
		Name: "code_route",
		Algorithm: &config.AlgorithmConfig{
			Type:        "multi_factor",
			MultiFactor: mfCfg,
		},
	}

	router := &OpenAIRouter{}
	selector := router.newDecisionMultiFactorSelector(mfCfg)

	selResult, err := selector.Select(t.Context(), &selection.SelectionContext{
		Query:                "Implement a lock-free ring buffer in Go.",
		DecisionName:         "code_route",
		SessionID:            "sess-extproc-42",
		UserID:               "user-9",
		InputTokens:          2048,
		ExpectedOutputTokens: 256,
		CandidateModels:      []config.ModelRef{{Model: "qwen-72b"}},
		AgenticSession: &selection.AgenticSessionContext{
			ID:            "sess-extproc-42",
			TurnIndex:     2,
			PreviousModel: "qwen-72b",
		},
	})
	if err != nil {
		t.Fatalf("selector.Select failed: %v", err)
	}
	if selResult.RuntimeDispatchPlan == nil || selResult.RuntimeManifest == nil {
		t.Fatalf("expected RuntimeDispatchPlan and RuntimeManifest on SelectionResult: %+v", selResult)
	}

	ctx := &RequestContext{
		RequestID:               "req-extproc-1",
		SessionID:               "sess-extproc-42",
		TurnIndex:               2,
		PreviousModel:           "qwen-72b",
		RequestModel:            "qwen-72b",
		VSRSelectedModel:        "qwen-72b",
		VSRSelectedDecisionName: "code_route",
		VSRSelectedDecision:     decision,
		IsStreamingResponse:     true,
		TTFTRecorded:            true,
		TTFTSeconds:             0.185,
		dispatchSelection:       selResult,
	}

	// 1. Verify dispatch affinity header injection.
	headerState := &routeHeaderState{}
	dispatch := &providerDispatch{
		logicalModel: "qwen-72b",
		decisionName: "code_route",
	}
	router.appendRuntimeDispatchHeaders(headerState, dispatch, ctx)
	foundSessionHeader := false
	foundPrefixHeader := false
	for _, h := range headerState.setHeaders {
		if h.Header == nil {
			continue
		}
		val := h.Header.Value
		if val == "" {
			val = string(h.Header.RawValue)
		}
		if h.Header.Key == "x-session-id" && strings.HasPrefix(val, "sr-") {
			foundSessionHeader = true
		}
		if h.Header.Key == "x-prefix-hash" && val != "" {
			foundPrefixHeader = true
		}
	}
	if !foundSessionHeader || !foundPrefixHeader {
		t.Fatalf("expected x-session-id and x-prefix-hash headers in routeHeaderState, got %+v", headerState.setHeaders)
	}

	// 2. Verify data-path feedback recording and shared observer identity.
	router.observeRuntimeMetricsFeedback(ctx, 1850*time.Millisecond, responseUsageMetrics{
		promptTokens:               2048,
		cachedPromptTokens:         1600,
		cachedPromptTokensReported: true,
		completionTokens:           150,
	})
	router.observeRuntimeMetricsStatusFailure(ctx, 504)

	fb := router.runtimeMetricsFeedback(*rmCfg)
	summary, ok := fb.Summary("qwen-72b", rmCfg.ModelIDs)
	if !ok {
		t.Fatal("expected feedback summary for qwen-72b in shared FeedbackObserver")
	}
	if summary.TotalRequests != 2 || summary.SuccessfulRequests != 1 || summary.TimeoutRequests != 1 {
		t.Fatalf("unexpected feedback counts: %+v", summary)
	}
	if summary.EWMA_TTFTMs == nil || *summary.EWMA_TTFTMs < 150 || *summary.EWMA_TTFTMs > 220 {
		t.Fatalf("expected EWMA_TTFTMs ~185ms, got %+v", summary.EWMA_TTFTMs)
	}

	// 3. Verify replay RouteDiagnostics includes runtime_execution evidence, manifest, and dispatch_plan.
	replayMap := sessionPolicyMapForReplay(ctx)
	if replayMap == nil {
		t.Fatal("expected non-nil sessionPolicyMapForReplay")
	}
	rtExec, ok := replayMap["runtime_execution"].(map[string]interface{})
	if !ok || rtExec["manifest"] == nil || rtExec["dispatch_plan"] == nil || rtExec["candidate_estimates"] == nil {
		t.Fatalf("expected manifest, dispatch_plan, and candidate_estimates in replay runtime_execution, got %+v", rtExec)
	}

	var _ = runtimemetrics.ProvenanceWorkers
}
