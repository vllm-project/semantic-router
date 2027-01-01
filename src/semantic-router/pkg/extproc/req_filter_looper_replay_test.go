package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func TestHandleLooperExecutionFailureIsVisibleAndTerminalInReplay(t *testing.T) {
	replayConfig := config.DefaultRouterReplayPluginConfig()
	router := &OpenAIRouter{
		Config: &config.RouterConfig{
			Looper: config.LooperConfig{Endpoint: "http://127.0.0.1:1"},
		},
		ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0)),
	}
	decision := &config.Decision{
		Name: "escalate-route",
		ModelRefs: []config.ModelRef{
			{Model: "model-a"},
			{Model: "model-b"},
		},
		Algorithm: &config.AlgorithmConfig{Type: "escalate"},
	}
	request := testNeutralRequest("router-entrypoint", "hello")
	ctx := &RequestContext{
		RequestID:                "replay-looper-failure",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		RouterReplayPluginConfig: &replayConfig,
		VSRSelectedDecision:      decision,
	}

	response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
	if err != nil {
		t.Fatalf("handleLooperExecution: %v", err)
	}
	appendRoutedResponseHeaders(response, ctx)
	if got := response.GetImmediateResponse().GetStatus().GetCode(); got != typev3.StatusCode_InternalServerError {
		t.Fatalf("looper failure status = %v, want %v", got, typev3.StatusCode_InternalServerError)
	}
	if ctx.RouterReplayID == "" {
		t.Fatal("looper failure was not captured in replay")
	}
	headerMap := headerValuesByName(response.GetImmediateResponse().Headers.SetHeaders)
	if headerMap[headers.RouterReplayID] != ctx.RouterReplayID {
		t.Fatalf("replay response header = %q, want %q", headerMap[headers.RouterReplayID], ctx.RouterReplayID)
	}
	record, found := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	if !found {
		t.Fatalf("replay record %q not found", ctx.RouterReplayID)
	}
	if record.ResponseStatus != 500 || record.LifecycleState != routerreplay.LifecycleFailed {
		t.Fatalf("replay terminal state = status %d / %q, want 500 / %q", record.ResponseStatus, record.LifecycleState, routerreplay.LifecycleFailed)
	}
	if record.SelectedModel != "" {
		t.Fatalf("failed selection recorded false final model %q", record.SelectedModel)
	}
	if record.EndedAt == nil || record.TerminalReason != "looper_execution_failed" {
		t.Fatalf("replay terminal metadata = ended_at %v / reason %q", record.EndedAt, record.TerminalReason)
	}
}

func TestHandleEscalatePartialFailurePersistsAccountingWithoutCandidateBody(t *testing.T) {
	server := newConfidencePartialFailureServer(t)
	defer server.Close()

	replayConfig := config.DefaultRouterReplayPluginConfig()
	router := &OpenAIRouter{
		Config: &config.RouterConfig{
			Looper: config.LooperConfig{Endpoint: server.URL},
			BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
				"small": {ParamSize: "1b"},
				"large": {ParamSize: "10b"},
			}},
		},
		ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0)),
	}
	gte := 0.0
	decision := &config.Decision{
		Name:      "escalate-partial-route",
		ModelRefs: []config.ModelRef{{Model: "small"}, {Model: "large"}},
		Algorithm: &config.AlgorithmConfig{
			Type:    "escalate",
			OnError: "fail",
			Escalate: &config.EscalateAlgorithmConfig{
				Order:  config.EscalateOrderSize,
				Accept: &config.EscalateAccept{Confidence: &config.EscalateConfidence{Method: "avg_logprob", GTE: &gte}},
			},
		},
	}
	request := testNeutralRequest("router-entrypoint", "hello")
	ctx := &RequestContext{
		RequestID:                "replay-confidence-partial",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		RouterReplayPluginConfig: &replayConfig,
		VSRSelectedDecision:      decision,
	}

	response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
	if err != nil {
		t.Fatalf("handleLooperExecution: %v", err)
	}
	appendRoutedResponseHeaders(response, ctx)
	record, found := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	assertConfidencePartialFailureReplay(t, response, record, found, ctx.RouterReplayID)
}

// An escalation that fails after two paid attempts keeps their spend and
// calls in the aggregate, and stays out of the savings comparison.
func TestFailedEscalationPaidAttemptsStayInTheAggregateSpend(t *testing.T) {
	server := newConfidencePartialFailureServer(t)
	defer server.Close()

	replayConfig := config.DefaultRouterReplayPluginConfig()
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 1000, CompletionPer1M: 2000}
	router := &OpenAIRouter{
		Config: &config.RouterConfig{
			Looper: config.LooperConfig{Endpoint: server.URL},
			BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
				"small": {ParamSize: "1b", Pricing: pricing},
				"large": {ParamSize: "10b", Pricing: pricing},
			}},
		},
		ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0)),
	}
	gte := 0.0
	decision := &config.Decision{
		Name:      "escalate-paid-failure",
		ModelRefs: []config.ModelRef{{Model: "small"}, {Model: "large"}},
		Algorithm: &config.AlgorithmConfig{
			Type: "escalate", OnError: "fail",
			Escalate: &config.EscalateAlgorithmConfig{
				Order:  config.EscalateOrderSize,
				Accept: &config.EscalateAccept{Confidence: &config.EscalateConfidence{Method: "avg_logprob", GTE: &gte}},
			},
		},
	}
	request := testNeutralRequest("router-entrypoint", "hello")
	ctx := &RequestContext{
		RequestID: "replay-paid-failure", Headers: map[string]string{}, SourceFormat: llmprotocol.OpenAIChatV1,
		SemanticRequest: request, RouterReplayPluginConfig: &replayConfig, VSRSelectedDecision: decision,
	}
	if _, err := router.handleLooperExecution(context.Background(), request, decision, ctx); err != nil {
		t.Fatalf("handleLooperExecution: %v", err)
	}

	response := router.handleRouterReplayAPI(context.Background(), "GET", "/api/v1/observability/replays/aggregate")
	var aggregate routerreplay.AggregateResponse
	if err := json.Unmarshal(response.GetImmediateResponse().Body, &aggregate); err != nil {
		t.Fatal(err)
	}
	summary := aggregate.Summary
	// Each attempt is 5 prompt and 2 completion tokens: 0.005 + 0.004.
	assertApproxFloat64(t, &summary.TotalSpend, 0.018)
	assertApproxFloat64(t, &summary.RouterCallSpend, 0.018)
	if aggregate.Lifecycle.Failed != 1 || summary.CostRecordCount != 0 || summary.Currency != "USD" ||
		summary.Coverage.RouterCalls != 2 || summary.Coverage.UnpricedRouterCalls != 0 ||
		summary.Coverage.PartlyPricedRecords != 1 || summary.Coverage.UnpricedReasons[store.UnpricedNotCompleted] != 1 ||
		len(summary.Coverage.BaselineUnavailable) != 0 {
		t.Fatalf("failed escalation aggregate = lifecycle %+v summary %+v", aggregate.Lifecycle, summary)
	}
}

func newConfidencePartialFailureServer(t *testing.T) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var requestBody struct {
			Model    string `json:"model"`
			Logprobs bool   `json:"logprobs"`
		}
		if err := json.NewDecoder(r.Body).Decode(&requestBody); err != nil {
			t.Errorf("decode request: %v", err)
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		if !requestBody.Logprobs {
			t.Errorf("confidence call did not request logprobs")
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"id": "chatcmpl-partial-confidence", "object": "chat.completion", "created": 1,
			"model": requestBody.Model,
			"choices": []map[string]interface{}{{
				"index": 0,
				"message": map[string]interface{}{
					"role": "assistant", "content": "candidate private answer must not escape",
				},
				"finish_reason": "stop",
			}},
			"usage": map[string]int{"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
		})
	}))
}

func assertConfidencePartialFailureReplay(
	t *testing.T,
	response *ext_proc.ProcessingResponse,
	record store.Record,
	found bool,
	replayID string,
) {
	t.Helper()
	assertConfidenceFailureResponse(t, response)
	assertPartialConfidenceRecord(t, record, found, replayID)
}

func assertConfidenceFailureResponse(t *testing.T, response *ext_proc.ProcessingResponse) {
	t.Helper()
	immediate := response.GetImmediateResponse()
	if immediate.GetStatus().GetCode() != typev3.StatusCode_InternalServerError ||
		strings.Contains(string(immediate.Body), "candidate private answer") {
		t.Fatalf("unsafe confidence failure response: status=%v body=%s", immediate.GetStatus().GetCode(), immediate.Body)
	}
}

func assertPartialConfidenceRecord(t *testing.T, record store.Record, found bool, replayID string) {
	t.Helper()
	if !found || record.SelectedModel != "" {
		t.Fatalf("replay record %q missing or recorded false final model %q", replayID, record.SelectedModel)
	}
	assertPartialConfidenceUsage(t, record)
	assertPartialConfidenceTrace(t, record)
}

// Neither answer carries logprobs, so neither can be judged: escalate moves
// on from the small model to the large one and fails with both attempts paid.
func assertPartialConfidenceUsage(t *testing.T, record store.Record) {
	t.Helper()
	if record.PromptTokens == nil || *record.PromptTokens != 10 ||
		record.CompletionTokens == nil || *record.CompletionTokens != 4 ||
		record.TotalTokens == nil || *record.TotalTokens != 14 {
		t.Fatalf("replay usage = prompt %v completion %v total %v, want 10/4/14", record.PromptTokens, record.CompletionTokens, record.TotalTokens)
	}
}

func assertPartialConfidenceTrace(t *testing.T, record store.Record) {
	t.Helper()
	if record.SelectionMethod != "escalate" || record.RouteDiagnostics == nil ||
		!strings.Contains(record.RouteDiagnostics.SelectionReasoning, "2 call attempts") ||
		!strings.Contains(record.RouteDiagnostics.SelectionReasoning, "small") ||
		!strings.Contains(record.RouteDiagnostics.SelectionReasoning, "large") {
		t.Fatalf("replay escalate trace = method %q diagnostics %+v", record.SelectionMethod, record.RouteDiagnostics)
	}
	if strings.Contains(record.ResponseBody, "candidate private answer") {
		t.Fatalf("replay response body leaked candidate answer: %q", record.ResponseBody)
	}
	looperTrace := record.RouteDiagnostics.Looper
	if looperTrace == nil || len(looperTrace.Attempts) != 2 {
		t.Fatalf("replay Looper trace = %+v, want two completed attempts", looperTrace)
	}
	for index, attempt := range looperTrace.Attempts {
		if attempt.Ordinal != index+1 || attempt.Status != string(looper.AttemptStatusSucceeded) ||
			attempt.Reason != string(looper.AttemptReasonUnusable) || attempt.Usage.TotalTokens != 7 {
			t.Fatalf("replay Looper attempt = %+v", attempt)
		}
	}
}

func TestHandleLooperExecutionRecordsFinalModelInReplay(t *testing.T) {
	server := newRatingsReplayServer()
	defer server.Close()

	replayConfig := config.DefaultRouterReplayPluginConfig()
	router := &OpenAIRouter{
		Config: &config.RouterConfig{
			Looper: config.LooperConfig{Endpoint: server.URL},
		},
		ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0)),
	}
	decision := &config.Decision{
		Name: "ratings-route",
		ModelRefs: []config.ModelRef{
			{Model: "model-a"},
			{Model: "model-b"},
		},
		Algorithm: &config.AlgorithmConfig{Type: "ratings"},
	}
	request := testNeutralRequest("router-entrypoint", "hello")
	ctx := &RequestContext{
		RequestID:                "replay-final-model",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		RouterReplayPluginConfig: &replayConfig,
		VSRSelectedDecision:      decision,
	}

	response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
	if err != nil {
		t.Fatalf("handleLooperExecution: %v", err)
	}
	appendRoutedResponseHeaders(response, ctx)
	record, found := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	assertFinalLooperReplay(t, response, ctx, record, found)
	// The answer spans both models' calls, so its record names no upstream.
	if record.RouteDiagnostics.Upstream != nil {
		t.Fatalf("a Looper answer named one upstream: %+v", record.RouteDiagnostics.Upstream)
	}
}

// Every Looper algorithm prices each call it makes at its model's rates, so
// the request's router calls carry the cost of its hops.
func TestLooperCallsArePricedForEachAlgorithm(t *testing.T) {
	for _, algorithm := range []string{"ratings", "remom", "escalate"} {
		t.Run(algorithm, func(t *testing.T) {
			var hops atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				hops.Add(1)
				writeRatingsReplayReply(w)
			}))
			defer server.Close()
			replayConfig := config.DefaultRouterReplayPluginConfig()
			pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 1000, CompletionPer1M: 2000}
			router := &OpenAIRouter{
				Config: &config.RouterConfig{
					Looper: config.LooperConfig{Endpoint: server.URL},
					BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
						"model-a": {Pricing: pricing}, "model-b": {Pricing: pricing},
					}},
				},
				ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0)),
			}
			decision := &config.Decision{
				Name:      algorithm + "-route",
				ModelRefs: []config.ModelRef{{Model: "model-a"}, {Model: "model-b"}},
				Algorithm: &config.AlgorithmConfig{Type: algorithm},
			}
			request := testNeutralRequest("router-entrypoint", "hello")
			ctx := &RequestContext{
				RequestID: "priced-" + algorithm, Headers: map[string]string{}, SourceFormat: llmprotocol.OpenAIChatV1,
				SemanticRequest: request, RouterReplayPluginConfig: &replayConfig, VSRSelectedDecision: decision,
			}
			if _, err := router.handleLooperExecution(context.Background(), request, decision, ctx); err != nil {
				t.Fatalf("handleLooperExecution: %v", err)
			}
			record, _ := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			if record.CostAccounting == nil || len(record.CostAccounting.RouterCalls) != 1 {
				t.Fatalf("looper calls were not recorded as router calls: %+v", record.CostAccounting)
			}
			calls := record.CostAccounting.RouterCalls[0]
			// each call is 3 prompt and 2 completion tokens: 0.003 + 0.004
			if n := int(hops.Load()); n < 2 || calls.Calls != n || calls.UnpricedCalls != 0 || calls.Currency != "USD" {
				t.Fatalf("%d calls made, router calls = %+v, want each one priced", n, calls)
			}
			assertApproxFloat64(t, calls.Cost, 0.007*float64(calls.Calls))
		})
	}
}

func newRatingsReplayServer() *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		writeRatingsReplayReply(w)
	}))
}

func writeRatingsReplayReply(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]interface{}{
		"id": "chatcmpl-replay-model", "object": "chat.completion", "created": 1, "model": "backend-model",
		"choices": []map[string]interface{}{{
			"index": 0, "message": map[string]interface{}{"role": "assistant", "content": "ok"}, "finish_reason": "stop",
		}},
		"usage": map[string]int{"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
	})
}

func assertFinalLooperReplay(
	t *testing.T,
	response *ext_proc.ProcessingResponse,
	ctx *RequestContext,
	record store.Record,
	found bool,
) {
	t.Helper()
	assertLooperResponseFinalModel(t, response, ctx)
	assertReplayFinalModel(t, record, found)
	assertReplayAggregateUsage(t, record)
	assertLooperCallsUnpriced(t, record)
}

// assertLooperCallsUnpriced checks the ratings request's router calls: its
// models have no price, so neither of its two calls has one.
func assertLooperCallsUnpriced(t *testing.T, record store.Record) {
	t.Helper()
	accounting := record.CostAccounting
	if accounting == nil || len(accounting.RouterCalls) != 1 {
		t.Fatalf("looper calls were not recorded as router calls: %+v", accounting)
	}
	want := store.RouterCallCost{
		Kind: store.RouterCallKindLooper, Calls: 2, PromptTokens: 6, CompletionTokens: 4, UnpricedCalls: 2,
		UnpricedReasons: map[string]int{store.UnpricedPricingNotConfigured: 2},
	}
	if !reflect.DeepEqual(accounting.RouterCalls[0], want) {
		t.Fatalf("looper router calls = %+v, want %+v", accounting.RouterCalls[0], want)
	}
}

func assertLooperResponseFinalModel(t *testing.T, response *ext_proc.ProcessingResponse, ctx *RequestContext) {
	t.Helper()
	if response == nil || response.GetImmediateResponse() == nil || ctx.RouterReplayID == "" {
		t.Fatalf("expected immediate response and replay record: response=%+v replay_id=%q", response, ctx.RouterReplayID)
	}
	headerMap := headerValuesByName(response.GetImmediateResponse().Headers.SetHeaders)
	if ctx.VSRSelectedModel != "model-b" || headerMap[headers.VSRSelectedModel] != "model-b" {
		t.Fatalf("final model mismatch: context=%q headers=%q", ctx.VSRSelectedModel, headerMap[headers.VSRSelectedModel])
	}
}

func assertReplayFinalModel(t *testing.T, record store.Record, found bool) {
	t.Helper()
	if !found || record.SelectedModel != "model-b" || record.RouteDiagnostics == nil ||
		record.RouteDiagnostics.SelectedModel != "model-b" {
		t.Fatalf("replay selected-model contract failed: found=%v record=%+v", found, record)
	}
}

func assertReplayAggregateUsage(t *testing.T, record store.Record) {
	t.Helper()
	if record.PromptTokens == nil || *record.PromptTokens != 6 ||
		record.CompletionTokens == nil || *record.CompletionTokens != 4 ||
		record.TotalTokens == nil || *record.TotalTokens != 10 {
		t.Fatalf("replay aggregate usage = prompt %v completion %v total %v, want 6/4/10", record.PromptTokens, record.CompletionTokens, record.TotalTokens)
	}
	if record.ActualCost != nil || record.BaselineCost != nil || record.CostSavings != nil {
		t.Fatalf("looper aggregate usage invented cross-model cost: actual %v baseline %v savings %v", record.ActualCost, record.BaselineCost, record.CostSavings)
	}
	if record.LifecycleState != routerreplay.LifecycleCompleted || record.EndedAt == nil {
		t.Fatalf("replay lifecycle = %q / %v, want completed with end time", record.LifecycleState, record.EndedAt)
	}
}

func TestLooperHopReplayUsesRecipeScopedDuplicateDecision(t *testing.T) {
	cfg := looperReplayRecipeConfig()
	// the hop's record names the algorithm that made the call
	cfg.Recipes[1].Profile.Decisions[0].Algorithm = &config.AlgorithmConfig{Type: config.DecisionAlgorithmEscalate}
	recorders, err := initializeReplayRecorders(cfg)
	if err != nil {
		t.Fatalf("initializeReplayRecorders() error = %v", err)
	}
	router := &OpenAIRouter{
		Config:             cfg,
		Cache:              &spyCache{},
		ReplayRecorders:    recorders,
		CredentialResolver: newTestCredentialResolver(cfg),
	}
	ctx := &RequestContext{
		Headers: map[string]string{},
		Hop:     &routing.Hop{Decision: "shared-route", Recipe: "second-recipe"},
	}

	requestHeaders := newRequestHeaders("POST", "/v1/chat/completions")
	requestHeaders.RequestHeaders.Headers.Headers = append(
		requestHeaders.RequestHeaders.Headers.Headers,
		&core.HeaderValue{Key: headers.RequestID, Value: "looper-internal-recipe"},
	)
	headerResponse, err := router.handleRequestHeaders(requestHeaders, ctx)
	if err != nil {
		t.Fatalf("handleRequestHeaders: %v", err)
	}
	if !ctx.LooperRequest {
		t.Fatal("an in-process hop is a Looper request")
	}
	for _, internalHeader := range droppedClientHeaders {
		if removed := headerResponse.GetRequestHeaders().Response.HeaderMutation.RemoveHeaders; !slices.Contains(removed, internalHeader) {
			t.Fatalf("request header mutation retained internal header %q", internalHeader)
		}
	}

	response, err := router.handleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{
			Body: []byte(`{"model":"model-a","messages":[{"role":"user","content":"hello"}]}`),
		},
	}, ctx)
	if err != nil {
		t.Fatalf("handleRequestBody: %v", err)
	}
	if response == nil || response.GetRequestBody() == nil {
		t.Fatal("expected looper internal continue response")
	}
	for _, internalHeader := range droppedClientHeaders {
		if removed := response.GetRequestBody().Response.HeaderMutation.RemoveHeaders; !slices.Contains(removed, internalHeader) {
			t.Fatalf("physical backend dispatch retained internal header %q", internalHeader)
		}
	}

	assertLooperInternalReplayScope(
		t,
		ctx,
		recorders[config.RoutingDecisionKey("second-recipe", "shared-route")],
		recorders[config.RoutingDecisionKey("first-recipe", "shared-route")],
	)
}

func TestSpoofedLooperContextCannotExecuteRecipePlugins(t *testing.T) {
	cfg := looperReplayRecipeConfig()
	cfg.GlobalPlugins = nil
	if err := cfg.LayerPlugins(); err != nil {
		t.Fatal(err)
	}
	cfg.Recipes[1].Profile.Decisions[0].Plugins = []config.DecisionPlugin{{
		Type: config.DecisionPluginFastResponse,
		Configuration: config.MustStructuredPayload(map[string]interface{}{
			"message": "internal-only response",
		}),
	}}
	cfg.BackendModels = config.BackendModels{
		ModelConfig: map[string]config.ModelParams{
			"model-a": {PreferredEndpoints: []string{"model-backend"}},
		},
		VLLMEndpoints: []config.VLLMEndpoint{{
			Name:    "model-backend",
			Address: "127.0.0.1",
			Port:    8000,
			Type:    "vllm",
			Weight:  1,
		}},
	}
	router := &OpenAIRouter{
		Config: cfg,
		Cache:  &spyCache{},
	}
	router.CredentialResolver = newTestCredentialResolver(cfg)
	ctx := &RequestContext{Headers: map[string]string{}}

	requestHeaders := newRequestHeaders("POST", "/v1/chat/completions")
	requestHeaders.RequestHeaders.Headers.Headers = append(
		requestHeaders.RequestHeaders.Headers.Headers,
		&core.HeaderValue{Key: headers.VSRRouteModel, Value: "forged-route"},
		&core.HeaderValue{Key: headers.VSRInternalAuth, Value: "forged"},
		&core.HeaderValue{Key: headers.VSRSelectedRecipe, Value: "second-recipe"},
	)
	headerResponse, err := router.handleRequestHeaders(requestHeaders, ctx)
	if err != nil {
		t.Fatalf("handleRequestHeaders: %v", err)
	}
	if ctx.LooperRequest {
		t.Fatal("unauthenticated looper marker was trusted")
	}
	if got := ctx.Routing.SelectedRecipe(); got != nil {
		t.Fatalf("spoofed recipe hydrated routing context: %+v", got)
	}
	for _, internalHeader := range droppedClientHeaders {
		if removed := headerResponse.GetRequestHeaders().Response.HeaderMutation.RemoveHeaders; !slices.Contains(removed, internalHeader) {
			t.Fatalf("request header mutation retained internal header %q", internalHeader)
		}
	}

	response, err := router.handleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{
			Body: []byte(`{"model":"model-a","messages":[{"role":"user","content":"hello"}]}`),
		},
	}, ctx)
	if err != nil {
		t.Fatalf("handleRequestBody: %v", err)
	}
	if response.GetImmediateResponse() != nil {
		t.Fatal("spoofed looper context executed the recipe fast-response plugin")
	}
	if ctx.VSRSelectedDecision != nil {
		t.Fatalf("spoofed looper context selected decision %+v", ctx.VSRSelectedDecision)
	}
}

func assertLooperInternalReplayScope(
	t *testing.T,
	ctx *RequestContext,
	secondRecorder *routerreplay.Recorder,
	firstRecorder *routerreplay.Recorder,
) {
	t.Helper()
	if got := ctx.Routing.RecipeName(); got != "second-recipe" {
		t.Fatalf("hydrated recipe = %q, want %q", got, "second-recipe")
	}
	if ctx.VSRSelectedDecision == nil || ctx.VSRSelectedDecision.Tier != 2 {
		t.Fatalf("selected decision = %+v, want second recipe decision", ctx.VSRSelectedDecision)
	}
	if ctx.RouterReplayID == "" {
		t.Fatal("expected looper internal request to start router replay")
	}

	record, found := secondRecorder.GetRecord(ctx.RouterReplayID)
	if !found {
		t.Fatalf("replay record %q not found in second recipe recorder", ctx.RouterReplayID)
	}
	if record.Recipe != "second-recipe" || record.Decision != "shared-route" {
		t.Fatalf("replay scope = recipe %q decision %q", record.Recipe, record.Decision)
	}
	if record.DecisionTier != 2 {
		t.Fatalf("replay decision tier = %d, want 2", record.DecisionTier)
	}
	if record.OriginalModel != "Escalate" {
		t.Fatalf("hop record original model = %q, want its algorithm Escalate", record.OriginalModel)
	}
	assertHopCostCountedInParent(t, record)

	if records := firstRecorder.ListAllRecords(); len(records) != 0 {
		t.Fatalf("first recipe recorder received %d records, want 0", len(records))
	}
}

func TestLooperHopLabelNamesTheDecisionsAlgorithm(t *testing.T) {
	for algorithm, want := range map[string]string{
		config.DecisionAlgorithmEscalate: "Escalate",
		config.DecisionAlgorithmRatings:  "Ratings",
		config.DecisionAlgorithmReMoM:    "ReMoM",
		"":                               "Looper",
	} {
		decision := &config.Decision{Algorithm: &config.AlgorithmConfig{Type: algorithm}}
		if got := looperHopLabel(decision); got != want {
			t.Errorf("looperHopLabel(%q) = %q, want %q", algorithm, got, want)
		}
	}
	if got := looperHopLabel(&config.Decision{}); got != "Looper" {
		t.Errorf("looperHopLabel(no algorithm) = %q, want Looper", got)
	}
}

// assertHopCostCountedInParent checks that a hop's own record defers its cost
// to the record of the request that made the hop.
func assertHopCostCountedInParent(t *testing.T, record store.Record) {
	t.Helper()
	if record.CostAccounting == nil || record.CostAccounting.UnpricedReason != store.UnpricedCountedInParent {
		t.Fatalf("hop record cost accounting = %+v, want it counted in its parent", record.CostAccounting)
	}
}

func TestHydrateLooperRoutingContextPreservesResolvedRouting(t *testing.T) {
	cfg := looperReplayRecipeConfig()
	router := &OpenAIRouter{Config: cfg}
	firstRecipe, ok := cfg.RecipeByName("first-recipe")
	if !ok {
		t.Fatal("first recipe not found")
	}
	ctx := &RequestContext{
		LooperRequest: true,
		Headers: map[string]string{
			headers.VSRSelectedRecipe: "second-recipe",
		},
	}
	ctx.Routing.SelectRecipe(firstRecipe)

	router.hydrateLooperRoutingContext(ctx)

	if got := ctx.Routing.SelectedRecipe(); got != firstRecipe {
		t.Fatalf("resolved routing was overwritten: got %+v, want %+v", got, firstRecipe)
	}
}

func looperReplayRecipeConfig() *config.RouterConfig {
	cfg := &config.RouterConfig{
		BackendModels: config.BackendModels{
			ModelConfig: map[string]config.ModelParams{
				"model-a": {PreferredEndpoints: []string{"model-backend"}},
			},
			VLLMEndpoints: []config.VLLMEndpoint{{
				Name: "model-backend", Address: "127.0.0.1", Port: 8000, Type: "vllm", Weight: 1,
			}},
		},
		GlobalPlugins: []config.DecisionPlugin{replayTestPlugin(map[string]interface{}{"enabled": true})},
		RouterReplay: config.RouterReplayConfig{
			StoreBackend: "memory",
		},
		Recipes: []config.RoutingRecipe{
			{
				Name: "first-recipe",
				Profile: config.RoutingProfile{Decisions: []config.Decision{
					{
						Name:      "shared-route",
						Tier:      1,
						ModelRefs: []config.ModelRef{{Model: "model-a"}},
					},
				}},
			},
			{
				Name: "second-recipe",
				Profile: config.RoutingProfile{Decisions: []config.Decision{
					{
						Name:      "shared-route",
						Tier:      2,
						ModelRefs: []config.ModelRef{{Model: "model-a"}},
					},
				}},
			},
		},
	}
	if err := cfg.LayerPlugins(); err != nil {
		panic(err)
	}
	return cfg
}
