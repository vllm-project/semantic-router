package extproc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
)

func decodeTestJSON[T any](t *testing.T, w http.ResponseWriter, r *http.Request, dst *T) bool {
	t.Helper()
	if err := json.NewDecoder(r.Body).Decode(dst); err != nil {
		t.Errorf("decode request body: %v", err)
		http.Error(w, err.Error(), http.StatusBadRequest)
		return false
	}
	return true
}

func newStandaloneStreamingRouter(t *testing.T, endpoint, decisionYAML string) *OpenAIRouter {
	t.Helper()
	configYAML := strings.NewReplacer(
		"BACKEND", strings.TrimPrefix(endpoint, "http://"),
		"DECISION", "        "+strings.ReplaceAll(strings.TrimSpace(decisionYAML), "\n", "\n        ")+"\n",
	).Replace(looperEquivalenceConfig)
	cfg, err := config.ParseYAMLBytes([]byte(configYAML))
	require.NoError(t, err)
	enabled := true
	cfg.Looper.Streaming.Enabled = &enabled
	return newLooperRouter(t, cfg)
}

func planStandaloneStream(t *testing.T, ctx context.Context, router *OpenAIRouter, reqID, body string) (routing.Engine, *routing.Plan) {
	t.Helper()
	engine := looperAdapters["sessions"](router)
	header := routing.Header{
		{Name: ":method", Value: "POST"},
		{Name: ":path", Value: "/v1/chat/completions"},
		{Name: ":authority", Value: "router"},
		{Name: ":scheme", Value: "http"},
		{Name: "content-type", Value: "application/json"},
		{Name: "x-request-id", Value: reqID},
	}
	plan, err := engine.Plan(ctx, &routing.Request{Header: header, Body: []byte(body)})
	require.NoError(t, err)
	require.Nil(t, plan.Immediate)
	require.NotNil(t, plan.Call)
	return engine, plan
}

func TestLooperStreaming_BudgetDeadlineEnforced(t *testing.T) {
	t.Run("prepare timeout returns 504 not 499", func(t *testing.T) {
		panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-time.After(250 * time.Millisecond):
			case <-r.Context().Done():
				return
			}
			writeFusionReplayCompletion(w, "panel-a", []map[string]interface{}{{
				"index":         0,
				"message":       map[string]interface{}{"role": "assistant", "content": "late panel"},
				"finish_reason": "stop",
			}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
		}))
		defer panelServer.Close()

		router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
		replayConfig := config.DefaultRouterReplayPluginConfig()
		request := testNeutralRequest("router-entrypoint", "deadline prepare test")
		request.Stream = true
		reqCtx := &RequestContext{
			RequestID:                "req-prepare-deadline",
			SourceFormat:             llmprotocol.OpenAIChatV1,
			SemanticRequest:          request,
			ExpectStreamingResponse:  true,
			RouterReplayRecorder:     recorder,
			RouterReplayPluginConfig: &replayConfig,
		}
		decision := &config.Decision{
			Name: "fusion-deadline-stream",
			Algorithm: &config.AlgorithmConfig{
				Type:   config.DecisionAlgorithmFusion,
				Budget: &config.AlgorithmBudget{Deadline: "60ms", MaxCalls: 3},
				Fusion: &config.FusionAlgorithmConfig{
					Model:                "judge",
					AnalysisModels:       []string{"panel-a", "panel-b"},
					QuorumFailurePolicy:  config.FusionQuorumFailurePolicyFallback,
					QuorumFallbackTarget: "backup-model",
				},
			},
		}

		resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
		require.NoError(t, err)
		require.NotNil(t, resp.GetImmediateResponse())
		require.EqualValues(t, 504, resp.GetImmediateResponse().GetStatus().GetCode())
		require.False(t, reqCtx.LooperStreamingActive)

		record, ok := recorder.GetRecord(reqCtx.RouterReplayID)
		require.True(t, ok)
		require.Equal(t, 504, record.ResponseStatus)
		require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
		require.Equal(t, "looper_streaming_deadline_exceeded", record.TerminalReason)
	})

	t.Run("standalone ResponseStartDeadline enforces remaining deadline on slow final synthesis", func(t *testing.T) {
		var mu sync.Mutex
		var seenModels []string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			mu.Lock()
			seenModels = append(seenModels, req.Model)
			mu.Unlock()
			if req.Stream {
				select {
				case <-time.After(3 * time.Second):
				case <-r.Context().Done():
					return
				}
				writeScriptedStream(w, req.Model, "too late")
				return
			}
			time.Sleep(20 * time.Millisecond)
			writeScriptedCompletion(w, req.Model, "panel answer from "+req.Model, false, 1, false)
		}))
		defer server.Close()

		router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
algorithm:
  type: fusion
  budget: {deadline: 600ms, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, plan := planStandaloneStream(t, ctx, router, "req-standalone-deadline", looperClientStreamed)
		defer plan.Finish(nil)
		require.False(t, plan.Call.ResponseStartDeadline.IsZero(), "standalone final synthesis call must carry remaining budget deadline")

		execStarted := time.Now()
		result, execErr := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
		require.Less(t, time.Since(execStarted), 1500*time.Millisecond, "remaining budget deadline must abort slow final synthesis before 1500ms")
		require.NoError(t, execErr)
		require.NotNil(t, result)
		require.NotNil(t, result.Response)
		defer result.Response.Body.Close()
		require.Equal(t, http.StatusGatewayTimeout, result.Response.StatusCode)
		mu.Lock()
		defer mu.Unlock()
		require.Contains(t, seenModels, "judge")
	})

	t.Run("envoy mode caps x-envoy-upstream-rq-timeout-ms to remaining budget", func(t *testing.T) {
		panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model string `json:"model"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			time.Sleep(40 * time.Millisecond)
			writeFusionReplayCompletion(w, req.Model, []map[string]interface{}{{
				"index":         0,
				"message":       map[string]interface{}{"role": "assistant", "content": "panel ok"},
				"finish_reason": "stop",
			}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
		}))
		defer panelServer.Close()

		router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
		replayConfig := config.DefaultRouterReplayPluginConfig()
		request := testNeutralRequest("router-entrypoint", "envoy budget timeout header")
		request.Stream = true
		reqCtx := &RequestContext{
			RequestID:                "req-envoy-budget-timeout",
			SourceFormat:             llmprotocol.OpenAIChatV1,
			SemanticRequest:          request,
			ExpectStreamingResponse:  true,
			RouterReplayRecorder:     recorder,
			RouterReplayPluginConfig: &replayConfig,
		}
		decision := &config.Decision{
			Name: "fusion-envoy-budget-timeout",
			Reliability: &config.DecisionReliability{
				TotalTimeout: "5s",
			},
			Algorithm: &config.AlgorithmConfig{
				Type:   config.DecisionAlgorithmFusion,
				Budget: &config.AlgorithmBudget{Deadline: "300ms", MaxCalls: 3},
				Fusion: &config.FusionAlgorithmConfig{
					Model:          "judge",
					AnalysisModels: []string{"panel-a", "panel-b"},
					AnalysisMode:   config.FusionAnalysisModeOneCall,
				},
			},
		}
		reqCtx.VSRSelectedDecision = decision

		resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
		require.NoError(t, err)
		require.Nil(t, resp.GetImmediateResponse())
		router.addEnvoyReliabilityHeaders(resp, reqCtx)
		setHeaders := headerValuesByName(resp.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
		timeoutHeader := setHeaders[headers.EnvoyUpstreamRqTimeoutMs]
		require.NotEmpty(t, timeoutHeader)
		var timeoutMs int64
		_, scanErr := fmt.Sscanf(timeoutHeader, "%d", &timeoutMs)
		require.NoError(t, scanErr)
		require.GreaterOrEqual(t, timeoutMs, int64(1))
		require.Less(t, timeoutMs, int64(300), "x-envoy-upstream-rq-timeout-ms must be capped to remaining budget (< 300ms), not decision 5000ms")
	})
}

func TestLooperStreaming_QuorumFallbackBudget(t *testing.T) {
	t.Run("max_calls=2 fails closed before second panel and never dispatches fallback", func(t *testing.T) {
		var calls atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer server.Close()

		router, recorder := newConfiguredFusionStreamingRouter(t, server.URL, "vllm", "          api_key: sk-judge-secret")
		replayConfig := config.DefaultRouterReplayPluginConfig()
		request := testNeutralRequest("router-entrypoint", "budget bounds quorum fallback")
		request.Stream = true
		reqCtx := &RequestContext{
			RequestID:                "req-quorum-budget-2",
			SourceFormat:             llmprotocol.OpenAIChatV1,
			SemanticRequest:          request,
			ExpectStreamingResponse:  true,
			RouterReplayRecorder:     recorder,
			RouterReplayPluginConfig: &replayConfig,
		}
		decision := &config.Decision{
			Name: "fusion-quorum-budget-2",
			Algorithm: &config.AlgorithmConfig{
				Type:   config.DecisionAlgorithmFusion,
				Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 2},
				Fusion: &config.FusionAlgorithmConfig{
					Model:                "judge",
					AnalysisModels:       []string{"panel-a", "panel-b"},
					MaxConcurrent:        1,
					QuorumFailurePolicy:  config.FusionQuorumFailurePolicyFallback,
					QuorumFallbackTarget: "backup-model",
				},
			},
		}

		resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
		require.NoError(t, err)
		require.NotNil(t, resp.GetImmediateResponse())
		require.EqualValues(t, 502, resp.GetImmediateResponse().GetStatus().GetCode())
		require.False(t, reqCtx.LooperStreamingActive)
		require.Equal(t, int32(1), calls.Load(), "reserved final hop + 1 panel hop fills max_calls=2; 2nd panel and fallback must not run")
	})

	t.Run("max_calls=3 allows quorum fallback streaming without outer fallback", func(t *testing.T) {
		var mu sync.Mutex
		var calls []string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			mu.Lock()
			calls = append(calls, req.Model)
			mu.Unlock()
			if req.Model == "model-a" || req.Model == "model-b" {
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			writeScriptedStream(w, req.Model, "quorum fallback ok")
		}))
		defer server.Close()

		router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: model-c}]
fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [500, 503]}
algorithm:
  type: fusion
  budget: {deadline: 2s, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 1
    min_successful_responses: 1
    quorum_failure_policy: fallback
    quorum_fallback_target: model-c
`)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		engine, plan := planStandaloneStream(t, ctx, router, "req-quorum-budget-3", looperClientStreamed)
		defer plan.Finish(nil)
		require.Nil(t, plan.Call.Fallback, "outer fallback must be disabled for Looper streaming")

		result, err := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
		require.NoError(t, err)
		require.NotNil(t, result.Response)
		defer result.Response.Body.Close()
		out, err := engine.Respond(ctx, plan, &routing.UpstreamResponse{
			Status: result.Response.StatusCode, Header: routingHeaderOf(result.Response.Header), Body: result.Response.Body,
		})
		require.NoError(t, err)
		require.Equal(t, http.StatusOK, out.Status)
		if out.Stream != nil {
			for {
				if _, nextErr := out.Stream.Next(); nextErr != nil {
					break
				}
			}
		}

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, calls, 3)
		require.ElementsMatch(t, []string{"model-a", "model-b"}, calls[:2])
		require.Equal(t, "model-c", calls[2])
	})
}

func TestStandaloneLooperStreaming_NoOuterFallback(t *testing.T) {
	for _, failStatus := range []int{http.StatusServiceUnavailable, http.StatusTooManyRequests} {
		t.Run(fmt.Sprintf("status_%d", failStatus), func(t *testing.T) {
			var mu sync.Mutex
			var calls []string
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Model  string `json:"model"`
					Stream bool   `json:"stream"`
				}
				if !decodeTestJSON(t, w, r, &req) {
					return
				}
				mu.Lock()
				calls = append(calls, req.Model)
				mu.Unlock()
				if req.Model == "judge" || req.Model == "model-c" {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(failStatus)
					_, _ = fmt.Fprintf(w, `{"error":{"message":"failed %d","type":"server_error"}}`, failStatus)
					return
				}
				writeScriptedCompletion(w, req.Model, "panel "+req.Model, false, 1, false)
			}))
			defer server.Close()

			router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: judge}, {model: model-c}]
fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [429, 503]}
plugins:
  - type: router_replay
    configuration: {enabled: true}
algorithm:
  type: fusion
  budget: {deadline: 2s, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)
			recorder := router.resolveReplayRecorder(nil, "looper_route")
			require.NotNil(t, recorder)

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			engine, plan := planStandaloneStream(t, ctx, router, fmt.Sprintf("req-no-outer-fb-%d", failStatus), looperClientStreamed)
			defer plan.Finish(nil)
			require.Nil(t, plan.Call.Fallback, "Standalone plan.Call.Fallback must be nil for Looper streaming")

			result, err := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
			require.NoError(t, err)
			require.NotNil(t, result.Response)
			defer result.Response.Body.Close()

			out, err := engine.Respond(ctx, plan, &routing.UpstreamResponse{
				Status: result.Response.StatusCode, Header: routingHeaderOf(result.Response.Header), Body: result.Response.Body,
			})
			require.NoError(t, err)
			require.Equal(t, failStatus, out.Status)
			require.Contains(t, string(out.Body), "error")
			plan.Finish(nil)

			mu.Lock()
			seen := append([]string(nil), calls...)
			mu.Unlock()
			require.NotContains(t, seen, "model-c", "outer fallback must never be invoked on model-c")
			require.Len(t, seen, 3)

			replayID := out.Header.Get(headers.RouterReplayID)
			require.NotEmpty(t, replayID)
			record, ok := recorder.GetRecord(replayID)
			require.True(t, ok)
			require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
			require.NotNil(t, record.PromptTokens)
			require.Equal(t, 20, *record.PromptTokens)
			require.NotNil(t, record.CompletionTokens)
			require.Equal(t, 10, *record.CompletionTokens)
			require.NotNil(t, record.TotalTokens)
			require.Equal(t, 30, *record.TotalTokens)
		})
	}
}

func TestLooperStreaming_HeldGuardCacheAndReplayTrace(t *testing.T) {
	annotate := jailbreakGuard(config.ResponseGuardAnnotate, "")
	annotate.Rules[0].Details = true
	holdBenign := jailbreakGuard(config.ResponseGuardAnnotate, "")
	holdBenign.HoldStream = true

	for _, tc := range []struct {
		name      string
		guard     config.ResponseGuardPluginConfig
		jailbreak float32
		block     bool
		annotated bool
		omitUsage bool
	}{
		{"annotate_details", annotate, 0.95, false, true, false},
		{"hold_stream", holdBenign, 0.01, false, false, false},
		{"hold_stream_without_usage", holdBenign, 0.01, false, false, true},
		{"block", jailbreakGuard(config.ResponseGuardBlock, ""), 0.95, true, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Model string `json:"model"`
				}
				if !decodeTestJSON(t, w, r, &req) {
					return
				}
				writeFusionReplayCompletion(w, req.Model, []map[string]interface{}{{
					"index":         0,
					"message":       map[string]interface{}{"role": "assistant", "content": "panel insight"},
					"finish_reason": "stop",
				}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
			}))
			defer panelServer.Close()

			mockCache, _, _ := statusCacheRouter()
			enabled := true
			cfg := &config.RouterConfig{
				Looper: config.LooperConfig{
					Endpoint: panelServer.URL,
					Streaming: config.LooperStreamingConfig{
						Enabled: &enabled,
					},
				},
			}
			cfg.ClearRouteCache = true
			cfg.SemanticCache = config.SemanticCache{InUse: true}
			cfg.KeywordRules = []config.KeywordRule{responseStageKeyword()}
			cfg.JailbreakRules = []config.JailbreakRule{responseStageRule()}
			cfg.Memory = config.MemoryConfig{InUse: true, AutoStore: true}
			decision := keywordDecision(responseStageRouteName, guardPlugin(tc.guard), memoryTestPlugin(), cachePluginForTest())
			decision.Algorithm = &config.AlgorithmConfig{
				Type:   config.DecisionAlgorithmFusion,
				Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
				Fusion: &config.FusionAlgorithmConfig{
					Model:          "judge",
					AnalysisModels: []string{"panel-a", "panel-b"},
					AnalysisMode:   config.FusionAnalysisModeNone,
				},
			}
			cfg.Decisions = []config.Decision{decision}

			router, ctx := routerWithSelectedDecision(cfg, responseStageClassifier(t, cfg, newJailbreakDecider(tc.jailbreak)), responseStageRouteName)
			router.Cache = mockCache
			router.MemoryExtractor = memory.NewMemoryChunkStore(&noopMemoryStore{})
			recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
			router.ReplayRecorder = recorder
			replayConfig := config.DefaultRouterReplayPluginConfig()
			replayConfig.PromptCapture = config.PromptCaptureRaw

			request := testNeutralRequest("router-entrypoint", "hello")
			request.Stream = true
			ctx.RequestID = "req-held-guard-" + tc.name
			ctx.Headers["x-authz-user-id"] = "cache-test-user"
			ctx.SourceFormat = llmprotocol.OpenAIChatV1
			ctx.SemanticRequest = request
			ctx.ExpectStreamingResponse = true
			ctx.RequestQuery = "hello"
			ctx.CacheSemanticSafe = true
			ctx.RouterReplayRecorder = recorder
			ctx.RouterReplayPluginConfig = &replayConfig

			reqResp, err := router.handleLooperExecution(ctx.TraceContext, request, &decision, ctx)
			require.NoError(t, err)
			require.Nil(t, reqResp.GetImmediateResponse())
			require.True(t, ctx.LooperStreamingActive)
			require.NotNil(t, ctx.LooperExecutionTrace)

			resHeaderResp, err := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &ext_proc.HttpHeaders{
					Headers: &core.HeaderMap{
						Headers: []*core.HeaderValue{
							{Key: ":status", Value: "200"},
							{Key: "content-type", Value: "text/event-stream"},
						},
					},
				},
			}, ctx)
			require.NoError(t, err)
			require.NotNil(t, ctx.ResponseGuardHold, "response_guard must hold Looper stream")
			require.Equal(t, http_ext.ProcessingMode_BUFFERED, resHeaderResp.GetModeOverride().GetResponseBodyMode())

			sseChunks := []string{
				fmt.Sprintf(`data: {"id":"chatcmpl-guard-1","object":"chat.completion.chunk","created":1700000001,"model":"judge","choices":[{"index":0,"delta":{"role":"assistant","content":%q},"finish_reason":"stop"}]}`, unsafeAnswer),
			}
			if !tc.omitUsage {
				sseChunks = append(sseChunks, `data: {"id":"chatcmpl-guard-1","object":"chat.completion.chunk","created":1700000001,"model":"judge","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}`)
			}
			sseChunks = append(sseChunks, `data: [DONE]`)
			sseBody := strings.Join(sseChunks, "\n\n") + "\n\n"

			bodyResp, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: []byte(sseBody), EndOfStream: true},
			}, ctx)
			require.NoError(t, err)
			require.False(t, mockCache.addEntryCalled, "held Looper stream must never write to response cache")

			clientSSE := string(bodyResp.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
			record, ok := recorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)

			if tc.block {
				assertBlockedStream(t, llmprotocol.OpenAIChatV1, clientSSE, "jailbreak content detected", unsafeAnswer)
				require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
				require.Equal(t, "request_rejected", record.TerminalReason)
			} else if tc.annotated {
				require.Contains(t, clientSSE, "[Safety Warning]")
				require.Contains(t, clientSSE, "data: [DONE]")
				require.Contains(t, record.ResponseBody, "[Safety Warning]")
				require.Contains(t, record.ResponseBody, `"fusion":`)
			} else {
				require.Contains(t, clientSSE, unsafeAnswer)
				require.Contains(t, clientSSE, "data: [DONE]")
				require.NotContains(t, clientSSE, "stream_incomplete")
				require.Contains(t, record.ResponseBody, `"fusion":`)
				require.NotEqual(t, "upstream_stream_incomplete", record.TerminalReason)
				if tc.omitUsage {
					require.NotNil(t, record.TotalTokens)
					require.Greater(t, *record.TotalTokens, 15)
				}
			}
		})
	}
}

func TestLooperStreaming_SkipsStructuredOutputPass(t *testing.T) {
	var panelCalls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		panelCalls.Add(1)
		var req struct {
			Model string `json:"model"`
		}
		if !decodeTestJSON(t, w, r, &req) {
			return
		}
		writeFusionReplayCompletion(w, req.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "panel weather insight"},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	defer server.Close()

	router, recorder := newConfiguredFusionStreamingRouter(t, server.URL, "vllm", "          api_key: sk-judge-secret")
	replayConfig := config.DefaultRouterReplayPluginConfig()
	request := testNeutralRequest("router-entrypoint", "Do I need an umbrella?")
	request.Stream = true
	request.Tools = []llmprotocol.Tool{{
		Name:        "get_weather",
		Description: "Get weather",
		InputSchema: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}}}`),
	}}
	request.OutputFormat = llmprotocol.OutputFormat{
		Kind:   llmprotocol.OutputJSONSchema,
		Name:   "umbrella_advice",
		Schema: json.RawMessage(umbrellaSchema),
	}

	reqCtx := &RequestContext{
		RequestID:                "req-skip-structured-pass",
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		ExpectStreamingResponse:  true,
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	decision := &config.Decision{
		Name: "fusion-structured-stream",
		Algorithm: &config.AlgorithmConfig{
			Type:   config.DecisionAlgorithmFusion,
			Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
			Fusion: &config.FusionAlgorithmConfig{
				Model:          "judge",
				AnalysisModels: []string{"panel-a", "panel-b"},
				AnalysisMode:   config.FusionAnalysisModeOneCall,
			},
		},
	}

	resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, resp.GetImmediateResponse())
	require.Equal(t, ext_proc.CommonResponse_CONTINUE, resp.GetRequestBody().GetResponse().GetStatus())
	require.True(t, reqCtx.LooperStreamingActive)
	require.Nil(t, reqCtx.structuredOutputPass, "Looper streaming final dispatch must not plan a second structured-output call")
	require.Equal(t, int32(2), panelCalls.Load())
}

func TestLooperStreaming_NonStreamingFallbackReplyDoesNotCache(t *testing.T) {
	mockCache, router, _ := statusCacheRouter()
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	router.ReplayRecorder = recorder
	replayConfig := config.DefaultRouterReplayPluginConfig()
	decision := keywordDecision(responseStageRouteName, cachePluginForTest())
	router.Config.Decisions = []config.Decision{decision}
	ctx := withSelectedDecision(&RequestContext{
		RequestID:                "req-looper-nonstream-fallback-cache",
		Headers:                  map[string]string{"x-authz-user-id": "cache-test-user"},
		SourceFormat:             llmprotocol.OpenAIChatV1,
		TargetFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          testNeutralRequest("router-entrypoint", "hello"),
		RequestModel:             "router-entrypoint",
		VSRSelectedModel:         "judge",
		RequestQuery:             "hello",
		CacheSemanticSafe:        true,
		ExpectStreamingResponse:  true,
		LooperStreamingActive:    true,
		LooperTargetModel:        "judge",
		LooperIntermediateUsage:  looper.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}, &decision)
	router.startRouterReplay(ctx, "router-entrypoint", "judge", decision.Name)

	_, err := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &ext_proc.HttpHeaders{
			Headers: &core.HeaderMap{
				Headers: []*core.HeaderValue{
					{Key: ":status", Value: "200"},
					{Key: "content-type", Value: "application/json"},
				},
			},
		},
	}, ctx)
	require.NoError(t, err)
	require.False(t, ctx.IsStreamingResponse)

	jsonReply := `{"id":"chatcmpl-json-1","object":"chat.completion","created":1700000001,"model":"judge","choices":[{"index":0,"message":{"role":"assistant","content":"buffered fallback answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":6,"total_tokens":18}}`
	_, err = router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: []byte(jsonReply), EndOfStream: true},
	}, ctx)
	require.NoError(t, err)
	require.False(t, mockCache.addEntryCalled, "Looper streaming non-SSE 200 fallback reply must not write to response cache")

	require.NoError(t, router.handleProcessReceiveError(ctx, io.EOF))
	require.True(t, ctx.LooperUsageSettled)
	require.False(t, ctx.StreamingAborted)
	record, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.NotNil(t, record.TotalTokens)
	require.Equal(t, 33, *record.TotalTokens)
}

func TestLooperStreaming_GraphBudgetAndParity(t *testing.T) {
	spanRecorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	prevProvider := otel.GetTracerProvider()
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		_ = provider.Shutdown(context.Background())
		otel.SetTracerProvider(prevProvider)
	})

	fixture := looperFixture{
		name:    "fusion-streaming-budget-parity",
		request: looperClientStreamed,
		decision: `
      modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
      plugins:
        - type: router_replay
          configuration: {enabled: true, capture_response_body: true, prompt_capture: raw}
      algorithm:
        type: fusion
        budget: {deadline: 2s, max_calls: 3}
        on_error: skip
        fusion:
          model: judge
          analysis_models: [model-a, model-b]
          analysis_mode: one_call
          max_concurrent: 2
          min_successful_responses: 2`,
	}

	harness := newLooperHarness(t, fixture)
	recorder := harness.router.resolveReplayRecorder(nil, "looper_route")
	require.NotNil(t, recorder)
	enabled := true
	harness.router.Config.Looper.Streaming.Enabled = &enabled

	records := map[string]looperRecord{}
	replayIDs := map[string]string{}
	for _, adapter := range []string{"extproc", "sessions"} {
		before := len(spanRecorder.Ended())
		header := routing.Header{
			{Name: ":method", Value: "POST"},
			{Name: ":path", Value: "/v1/chat/completions"},
			{Name: ":authority", Value: "router"},
			{Name: ":scheme", Value: "http"},
			{Name: "content-type", Value: "application/json"},
			{Name: "x-request-id", Value: "parity-" + adapter},
			{Name: "x-fixture-client", Value: "the client's own header"},
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		engine := looperAdapters[adapter](harness.router)
		plan, err := engine.Plan(ctx, &routing.Request{Header: header, Body: []byte(fixture.request)})
		require.NoError(t, err)
		answer := plan.Immediate
		if answer == nil {
			answer = harness.send(t, ctx, engine, plan)
		}
		plan.Finish(nil)
		cancel()

		harness.backend.mu.Lock()
		calls := append([]looperCall(nil), harness.backend.calls...)
		harness.backend.calls = nil
		harness.backend.mu.Unlock()
		sort.SliceStable(calls, func(i, j int) bool {
			if calls[i].Route != calls[j].Route {
				return calls[i].Route < calls[j].Route
			}
			return string(calls[i].Body) < string(calls[j].Body)
		})
		require.Len(t, calls, 3, "%s must execute 2 panels + 1 final streaming synthesis", adapter)
		records[adapter] = looperRecord{Calls: calls, Response: normalizeLooperReply(answer)}
		replayIDs[adapter] = answer.Header.Get(headers.RouterReplayID)
		require.Equal(t, http.StatusOK, answer.Status)
		require.True(t, strings.HasPrefix(records[adapter].Response.Header["content-type"], "text/event-stream"))

		ended := spanRecorder.Ended()[before:]
		spanNames := map[string]bool{}
		for _, sp := range ended {
			spanNames[sp.Name()] = true
		}
		require.True(t, spanNames["graph.run"], "%s missing graph.run span", adapter)
		require.True(t, spanNames["graph.looper"], "%s missing graph.looper span", adapter)
		require.True(t, spanNames["graph.hop"], "%s missing graph.hop span", adapter)
	}

	require.Equal(t, encodeLooperRecord(t, records["extproc"]), encodeLooperRecord(t, records["sessions"]))
	for _, adapter := range []string{"extproc", "sessions"} {
		rec, ok := recorder.GetRecord(replayIDs[adapter])
		require.True(t, ok, "%s replay record missing", adapter)
		require.Equal(t, "judge", rec.SelectedModel)
		require.Contains(t, rec.ResponseBody, `"fusion":`)
	}
}

type refusingHopCaller struct {
	refusal *llmprotocol.ProtocolError
}

func (c refusingHopCaller) Call(ctx context.Context, _ *graph.HopRequest) (*graph.HopResponse, error) {
	noteLooperHopRefusal(&RequestContext{LooperRequest: true, TraceContext: ctx}, c.refusal)
	return &graph.HopResponse{
		Status: http.StatusBadRequest,
		Header: routing.Header{{Name: "content-type", Value: "application/json"}},
		Body:   []byte(`{"error":{"message":"multiple choices unsupported","code":"stream_multiple_choices"}}`),
	}, nil
}

func TestLooperStreaming_AllHopsRefusedKeeps400(t *testing.T) {
	router, recorder := newConfiguredFusionStreamingRouter(t, "http://127.0.0.1:1", "vllm", "          api_key: sk-judge-secret")
	router.hopCaller = refusingHopCaller{
		refusal: llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"stream_multiple_choices",
			"streaming with n > 1 is not supported",
			nil,
		),
	}
	replayConfig := config.DefaultRouterReplayPluginConfig()
	request := testNeutralRequest("router-entrypoint", "refuse every panel hop")
	request.Stream = true
	reqCtx := &RequestContext{
		RequestID:                "req-all-hops-refused",
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		ExpectStreamingResponse:  true,
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	decision := &config.Decision{
		Name: "fusion-all-hops-refused",
		Algorithm: &config.AlgorithmConfig{
			Type:   config.DecisionAlgorithmFusion,
			Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
			Fusion: &config.FusionAlgorithmConfig{
				Model:          "judge",
				AnalysisModels: []string{"panel-a", "panel-b"},
				AnalysisMode:   config.FusionAnalysisModeOneCall,
			},
		},
	}

	resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, resp.GetImmediateResponse())
	require.EqualValues(t, http.StatusBadRequest, resp.GetImmediateResponse().GetStatus().GetCode())
	require.False(t, reqCtx.LooperStreamingActive)
	require.NotNil(t, reqCtx.ImmediateProtocolError)
	require.Equal(t, "stream_multiple_choices", reqCtx.ImmediateProtocolError.Code)

	record, ok := recorder.GetRecord(reqCtx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, http.StatusBadRequest, record.ResponseStatus)
	require.Equal(t, "stream_multiple_choices", record.TerminalReason)
}

func cachePluginForTest() config.DecisionPlugin {
	return config.DecisionPlugin{
		Type: config.DecisionPluginResponseCache,
		Configuration: config.MustStructuredPayload(&config.ResponseCachePluginConfig{
			Enabled: true,
		}),
	}
}

func TestLooperStreaming_ReleasesPreRoutingLeaseAndSkipsFinalModelCache(t *testing.T) {
	panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		if !decodeTestJSON(t, w, r, &req) {
			return
		}
		writeFusionReplayCompletion(w, req.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "Panel answer from " + req.Model},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	defer panelServer.Close()

	for _, seedStaleJudgeEntry := range []bool{true, false} {
		name := "miss_does_not_leak_judge_singleflight_lease"
		if seedStaleJudgeEntry {
			name = "stale_judge_exact_entry_is_not_served_or_miscounted"
		}
		t.Run(name, func(t *testing.T) {
			router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
			router.Cache = &mockStreamingCache{}
			router.Config.SemanticCache.InUse = true
			router.Config.SemanticCache.BackendType = "memory"

			decision := config.Decision{
				Name: "fusion-cache-isolation",
				ModelRefs: []config.ModelRef{
					{Model: "panel-a"},
					{Model: "panel-b"},
					{Model: "judge"},
				},
				Plugins: []config.DecisionPlugin{{
					Type: config.DecisionPluginResponseCache,
					Configuration: config.MustStructuredPayload(map[string]interface{}{
						"enabled": true,
						"mode":    "exact_then_semantic",
					}),
				}},
				Algorithm: &config.AlgorithmConfig{
					Type:   config.DecisionAlgorithmFusion,
					Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
					Fusion: &config.FusionAlgorithmConfig{
						Model:          "judge",
						AnalysisModels: []string{"panel-a", "panel-b"},
						AnalysisMode:   config.FusionAnalysisModeOneCall,
						MaxConcurrent:  1,
					},
				},
			}
			router.Config.Decisions = []config.Decision{decision}
			selectedDecision := &router.Config.Decisions[0]

			request := testNeutralRequest("router-entrypoint", "shared prompt for fusion cache test")
			request.Stream = true
			replayConfig := config.DefaultRouterReplayPluginConfig()
			reqCtx := &RequestContext{
				RequestID:                "req-looper-cache-lease-" + name,
				Headers:                  map[string]string{"x-authz-user-id": "tenant-1"},
				SourceFormat:             llmprotocol.OpenAIChatV1,
				SemanticRequest:          request,
				ExpectStreamingResponse:  true,
				VSRSelectedDecision:      selectedDecision,
				RouterReplayRecorder:     recorder,
				RouterReplayPluginConfig: &replayConfig,
			}

			// Simulate pre-routing exact-cache miss on preliminary candidate "panel-a",
			// which acquires a singleflight Leader lease on "panel-a".
			preResp, preHit := router.handleCaching(reqCtx, selectedDecision.Name, "panel-a")
			require.Nil(t, preResp)
			require.False(t, preHit)
			require.True(t, reqCtx.CacheLease.Leader, "pre-routing miss must acquire a singleflight leader lease")
			require.Equal(t, "panel-a", reqCtx.CacheSelectedModel)
			panelALeaseIdentity := reqCtx.CacheLease.Identity

			service := router.responseCacheService()
			require.NotNil(t, service)

			canceled, cancel := context.WithCancel(context.Background())
			cancel()
			_, busyLease, _ := service.LookupExactCoalesced(canceled, cache.ExactLookup{Identity: panelALeaseIdentity})
			require.False(t, busyLease.Leader, "panel-a lease must be actively held before handleLooperExecution")

			// Compute the un-synthesized exact-cache identity that lookupFinalModelCache
			// would construct for "judge" if it were not bypassed.
			judgeProbeCtx := &RequestContext{
				Headers:               reqCtx.Headers,
				SourceFormat:          reqCtx.SourceFormat,
				VSRSelectedDecision:   selectedDecision,
				CacheSelectedModel:    "judge",
				CacheRequestModel:     reqCtx.CacheRequestModel,
				CacheExactFingerprint: reqCtx.CacheExactFingerprint,
			}
			judgeIdentity := service.ResolveIdentity(responseCacheIdentity(judgeProbeCtx, reqCtx.CacheRequestModel))
			if seedStaleJudgeEntry {
				require.NoError(t, service.StoreExact(context.Background(), cache.CacheWrite{
					Identity:     judgeIdentity,
					ResponseBody: []byte(`{"id":"chatcmpl-stale","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"stale single-model judge answer"},"finish_reason":"stop"}]}`),
					TTL:          cache.TTL(time.Minute),
				}))
			}

			dispatchResp, err := router.handleLooperExecution(context.Background(), request, selectedDecision, reqCtx)
			require.NoError(t, err)
			require.Nil(t, dispatchResp.GetImmediateResponse(), "Looper streaming must not serve stale judge exact cache or turn a hit into a dispatch failure")
			require.True(t, reqCtx.LooperStreamingActive)
			require.False(t, reqCtx.VSRCacheHit)
			require.False(t, reqCtx.CacheLease.Leader, "Looper streaming must not hold any singleflight leader lease after dispatch")

			mutatedBody := string(dispatchResp.GetRequestBody().GetResponse().GetBodyMutation().GetBody())
			require.Contains(t, mutatedBody, "Panel answer from")
			require.NotContains(t, mutatedBody, "stale single-model judge answer")

			// Verify pre-routing "panel-a" singleflight lease was released immediately.
			_, panelAFollowup, err := service.LookupExactCoalesced(canceled, cache.ExactLookup{Identity: panelALeaseIdentity})
			require.NoError(t, err)
			require.True(t, panelAFollowup.Leader, "pre-routing panel-a singleflight lease must be released upon entering Looper")
			service.ReleaseLease(panelAFollowup)

			if !seedStaleJudgeEntry {
				// Verify lookupFinalModelCache did not acquire and leak a singleflight
				// leader lease on "judge".
				_, judgeFollowup, err := service.LookupExactCoalesced(canceled, cache.ExactLookup{Identity: judgeIdentity})
				require.NoError(t, err)
				require.True(t, judgeFollowup.Leader, "judge singleflight key must not have a leaked leader lease")
				service.ReleaseLease(judgeFollowup)
			}
		})
	}
}

func TestLooperStreaming_StandaloneTotalTimeoutAndRetryBudgetCap(t *testing.T) {
	t.Run("standalone TotalTimeout bounds full SSE stream after headers arrive", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			if !req.Stream {
				writeScriptedCompletion(w, req.Model, "panel "+req.Model, false, 1, false)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprintf(w, "data: {\"id\":\"chatcmpl-slow\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"first \"},\"finish_reason\":null}]}\n\n", req.Model)
			if flusher, ok := w.(http.Flusher); ok {
				flusher.Flush()
			}
			select {
			case <-time.After(3 * time.Second):
				_, _ = fmt.Fprintf(w, "data: {\"id\":\"chatcmpl-slow\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"too-late\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", req.Model)
				if flusher, ok := w.(http.Flusher); ok {
					flusher.Flush()
				}
			case <-r.Context().Done():
			}
		}))
		defer server.Close()

		router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
algorithm:
  type: fusion
  budget: {deadline: 600ms, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		engine, plan := planStandaloneStream(t, ctx, router, "req-standalone-total-timeout", looperClientStreamed)
		defer plan.Finish(nil)

		require.Len(t, plan.Call.Reliability, 1)
		require.NotNil(t, plan.Call.Reliability[0].TotalTimeout)
		require.Greater(t, *plan.Call.Reliability[0].TotalTimeout, time.Duration(0))
		require.LessOrEqual(t, *plan.Call.Reliability[0].TotalTimeout, 600*time.Millisecond)

		execStarted := time.Now()
		result, err := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
		require.NoError(t, err)
		require.NotNil(t, result.Response)
		defer result.Response.Body.Close()
		require.Equal(t, http.StatusOK, result.Response.StatusCode)

		out, err := engine.Respond(ctx, plan, &routing.UpstreamResponse{
			Status: result.Response.StatusCode,
			Header: routingHeaderOf(result.Response.Header),
			Body:   result.Response.Body,
		})
		require.NoError(t, err)
		require.NotNil(t, out.Stream)

		var collected strings.Builder
		var streamErr error
		for {
			chunk, nextErr := out.Stream.Next()
			if len(chunk) > 0 {
				collected.Write(chunk)
			}
			if nextErr != nil {
				streamErr = nextErr
				break
			}
		}
		require.Error(t, streamErr)
		require.Less(t, time.Since(execStarted), 1500*time.Millisecond, "TotalTimeout must abort slow mid-stream SSE reads under algorithm.budget.deadline")
		require.Contains(t, collected.String(), "first ")
		require.NotContains(t, collected.String(), "too-late")
	})

	t.Run("max_calls=3 caps final synthesis retries to 0 in Standalone and Envoy", func(t *testing.T) {
		var judgeAttempts atomic.Int32
		var totalCalls atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			totalCalls.Add(1)
			if req.Model == "judge" {
				judgeAttempts.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"error":{"message":"overloaded","type":"server_error"}}`))
				return
			}
			writeScriptedCompletion(w, req.Model, "panel "+req.Model, false, 1, false)
		}))
		defer server.Close()

		router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
reliability:
  retry_count: 3
  retry_on: "5xx"
  retry_back_off_base: 1ms
algorithm:
  type: fusion
  budget: {deadline: 2s, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, plan := planStandaloneStream(t, ctx, router, "req-retry-cap-0", looperClientStreamed)
		defer plan.Finish(nil)

		require.Len(t, plan.Call.Reliability, 1)
		require.NotNil(t, plan.Call.Reliability[0].RetryCount)
		require.Equal(t, 0, *plan.Call.Reliability[0].RetryCount)

		result, err := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
		require.NoError(t, err)
		require.NotNil(t, result.Response)
		_ = result.Response.Body.Close()
		require.Equal(t, http.StatusServiceUnavailable, result.Response.StatusCode)
		require.Equal(t, int32(1), judgeAttempts.Load(), "max_calls=3 leaves zero retries for final synthesis")
		require.Equal(t, int32(3), totalCalls.Load(), "total physical calls must not exceed max_calls=3")

		// Verify Envoy mode emits matching x-envoy-max-retries: 0.
		envoyReq := testNeutralRequest("router-entrypoint", "envoy retry cap 0")
		envoyReq.Stream = true
		envoyDecision := &router.Config.Decisions[0]
		envoyCtx := &RequestContext{
			RequestID:               "req-envoy-retry-cap-0",
			SourceFormat:            llmprotocol.OpenAIChatV1,
			SemanticRequest:         envoyReq,
			ExpectStreamingResponse: true,
			VSRSelectedDecision:     envoyDecision,
		}
		envoyResp, err := router.handleLooperExecution(context.Background(), envoyReq, envoyDecision, envoyCtx)
		require.NoError(t, err)
		require.Nil(t, envoyResp.GetImmediateResponse())
		router.addEnvoyReliabilityHeaders(envoyResp, envoyCtx)
		setHeaders := headerValuesByName(envoyResp.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
		require.Equal(t, "0", setHeaders[headers.EnvoyMaxRetries])
	})

	t.Run("max_calls=4 allows exactly 1 final synthesis retry in Standalone and Envoy", func(t *testing.T) {
		var judgeAttempts atomic.Int32
		var totalCalls atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model  string `json:"model"`
				Stream bool   `json:"stream"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			totalCalls.Add(1)
			if req.Model == "judge" {
				if judgeAttempts.Add(1) == 1 {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = w.Write([]byte(`{"error":{"message":"transient 503","type":"server_error"}}`))
					return
				}
				writeScriptedStream(w, req.Model, "recovered on retry 1")
				return
			}
			writeScriptedCompletion(w, req.Model, "panel "+req.Model, false, 1, false)
		}))
		defer server.Close()

		router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
reliability:
  retry_count: 3
  retry_on: "5xx"
  retry_back_off_base: 1ms
algorithm:
  type: fusion
  budget: {deadline: 2s, max_calls: 4}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_, plan := planStandaloneStream(t, ctx, router, "req-retry-cap-1", looperClientStreamed)
		defer plan.Finish(nil)

		require.Len(t, plan.Call.Reliability, 1)
		require.NotNil(t, plan.Call.Reliability[0].RetryCount)
		require.Equal(t, 1, *plan.Call.Reliability[0].RetryCount)

		result, err := router.upstreamSet().Execute(ctx, plan.Call, looperListener)
		require.NoError(t, err)
		require.NotNil(t, result.Response)
		_ = result.Response.Body.Close()
		require.Equal(t, http.StatusOK, result.Response.StatusCode)
		require.Equal(t, int32(2), judgeAttempts.Load(), "judge should succeed on its 1 allowed retry")
		require.Equal(t, int32(4), totalCalls.Load(), "total physical calls must stay within max_calls=4")

		envoyReq := testNeutralRequest("router-entrypoint", "envoy retry cap 1")
		envoyReq.Stream = true
		envoyDecision := &router.Config.Decisions[0]
		envoyCtx := &RequestContext{
			RequestID:               "req-envoy-retry-cap-1",
			SourceFormat:            llmprotocol.OpenAIChatV1,
			SemanticRequest:         envoyReq,
			ExpectStreamingResponse: true,
			VSRSelectedDecision:     envoyDecision,
		}
		envoyResp, err := router.handleLooperExecution(context.Background(), envoyReq, envoyDecision, envoyCtx)
		require.NoError(t, err)
		require.Nil(t, envoyResp.GetImmediateResponse())
		router.addEnvoyReliabilityHeaders(envoyResp, envoyCtx)
		setHeaders := headerValuesByName(envoyResp.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
		require.Equal(t, "1", setHeaders[headers.EnvoyMaxRetries])
	})

	t.Run("higher max_calls does not inflate zero-retry route or widen tighter provider total_timeout", func(t *testing.T) {
		zeroRetries := 0
		remaining := 7
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{
						"judge": {
							Reliability: config.ProviderReliability{
								RetryCount:   &zeroRetries,
								TotalTimeout: "120ms",
							},
						},
					},
				},
			},
		}
		ctx := &RequestContext{
			LooperStreamingActive:  true,
			LooperTargetModel:      "judge",
			VSRSelectedModel:       "judge",
			looperBudgetDeadline:   time.Now().Add(2 * time.Second),
			looperRemainingRetries: &remaining,
		}
		override := router.effectiveCallReliability(ctx)
		require.Nil(t, override, "budget looser than provider total_timeout and retries must not inject overrides")
	})
}

func TestLooperStreaming_PreparePreservesUpstream429And503Status(t *testing.T) {
	for _, tc := range []struct {
		name       string
		failStatus int
	}{
		{name: "429_rate_limited", failStatus: http.StatusTooManyRequests},
		{name: "503_service_unavailable", failStatus: http.StatusServiceUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.failStatus)
				_, _ = fmt.Fprintf(w, `{"error":{"message":"upstream %d","type":"upstream_error"}}`, tc.failStatus)
			}))
			defer panelServer.Close()

			router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
			replayConfig := config.DefaultRouterReplayPluginConfig()
			request := testNeutralRequest("router-entrypoint", "upstream status passthrough")
			request.Stream = true
			reqCtx := &RequestContext{
				RequestID:                "req-prepare-status-" + tc.name,
				SourceFormat:             llmprotocol.OpenAIChatV1,
				SemanticRequest:          request,
				ExpectStreamingResponse:  true,
				RouterReplayRecorder:     recorder,
				RouterReplayPluginConfig: &replayConfig,
			}
			decision := &config.Decision{
				Name: "fusion-upstream-status-" + tc.name,
				Algorithm: &config.AlgorithmConfig{
					Type:   config.DecisionAlgorithmFusion,
					Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
					Fusion: &config.FusionAlgorithmConfig{
						Model:                  "judge",
						AnalysisModels:         []string{"panel-a", "panel-b"},
						MinSuccessfulResponses: 1,
						QuorumFailurePolicy:    config.FusionQuorumFailurePolicyFail,
					},
				},
			}

			resp, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
			require.NoError(t, err)
			require.NotNil(t, resp.GetImmediateResponse())
			require.EqualValues(t, tc.failStatus, resp.GetImmediateResponse().GetStatus().GetCode())
			require.False(t, reqCtx.LooperStreamingActive)

			record, ok := recorder.GetRecord(reqCtx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, tc.failStatus, record.ResponseStatus)
			require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
		})
	}
}

func TestLooperStreaming_SpendBudgetPreservedInReplay(t *testing.T) {
	newPanelServer := func(t *testing.T) *httptest.Server {
		t.Helper()
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var req struct {
				Model string `json:"model"`
			}
			if !decodeTestJSON(t, w, r, &req) {
				return
			}
			writeFusionReplayCompletion(w, req.Model, []map[string]interface{}{{
				"index":         0,
				"message":       map[string]interface{}{"role": "assistant", "content": "panel insight"},
				"finish_reason": "stop",
			}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
		}))
	}

	t.Run("held_clean_stream_without_usage_preserves_budget_report", func(t *testing.T) {
		panelServer := newPanelServer(t)
		defer panelServer.Close()

		holdBenign := jailbreakGuard(config.ResponseGuardAnnotate, "")
		holdBenign.HoldStream = true

		router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
		cfg := router.Config
		cfg.Budgets = config.BudgetsConfig{Run: &config.RunBudget{Limit: 5.0}}
		judgeParams := cfg.ModelConfig["judge"]
		judgeParams.Pricing = config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 1000}
		judgeParams.MaxOutputTokens = 1000
		cfg.ModelConfig["judge"] = judgeParams
		cfg.KeywordRules = []config.KeywordRule{responseStageKeyword()}
		cfg.JailbreakRules = []config.JailbreakRule{responseStageRule()}
		decision := keywordDecision(responseStageRouteName, guardPlugin(holdBenign))
		decision.Algorithm = &config.AlgorithmConfig{
			Type:   config.DecisionAlgorithmFusion,
			Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
			Fusion: &config.FusionAlgorithmConfig{
				Model:          "judge",
				AnalysisModels: []string{"panel-a", "panel-b"},
				AnalysisMode:   config.FusionAnalysisModeNone,
			},
		}
		cfg.Decisions = []config.Decision{decision}
		router.Classifier = responseStageClassifier(t, cfg, newJailbreakDecider(0.01))

		replayConfig := config.DefaultRouterReplayPluginConfig()
		request := testNeutralRequest("router-entrypoint", "hello")
		request.Stream = true
		ctx := withSelectedDecision(&RequestContext{
			RequestID:                "req-held-budget-" + t.Name(),
			Headers:                  map[string]string{headers.AuthzUserID: "budget-user", "x-claude-code-session-id": t.Name() + "-held"},
			TraceContext:             context.Background(),
			SourceFormat:             llmprotocol.OpenAIChatV1,
			SemanticRequest:          request,
			RequestModel:             "router-entrypoint",
			ExpectStreamingResponse:  true,
			RouterReplayRecorder:     recorder,
			RouterReplayPluginConfig: &replayConfig,
		}, &decision)

		reqResp, err := router.handleLooperExecution(ctx.TraceContext, request, &decision, ctx)
		require.NoError(t, err)
		require.Nil(t, reqResp.GetImmediateResponse())
		require.True(t, ctx.LooperStreamingActive)
		require.NotNil(t, ctx.spend)

		resHeaderResp, err := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &ext_proc.HttpHeaders{
				Headers: &core.HeaderMap{
					Headers: []*core.HeaderValue{
						{Key: ":status", Value: "200"},
						{Key: "content-type", Value: "text/event-stream"},
					},
				},
			},
		}, ctx)
		require.NoError(t, err)
		require.NotNil(t, ctx.ResponseGuardHold)
		require.Equal(t, http_ext.ProcessingMode_BUFFERED, resHeaderResp.GetModeOverride().GetResponseBodyMode())

		sseBody := strings.Join([]string{
			`data: {"id":"chatcmpl-budget-1","object":"chat.completion.chunk","created":1700000001,"model":"judge","choices":[{"index":0,"delta":{"role":"assistant","content":"safe answer"},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
		}, "\n\n") + "\n\n"
		_, err = router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
			ResponseBody: &ext_proc.HttpBody{Body: []byte(sseBody), EndOfStream: true},
		}, ctx)
		require.NoError(t, err)
		router.finishRequestSpend(ctx)

		record, ok := recorder.GetRecord(ctx.RouterReplayID)
		require.True(t, ok)
		require.NotNil(t, record.TotalTokens)
		require.Greater(t, *record.TotalTokens, 15)
		require.NotNil(t, record.CostAccounting)
		require.NotNil(t, record.CostAccounting.Budget, "held clean stream without usage must not erase CostAccounting.Budget")
		require.Equal(t, "run", record.CostAccounting.Budget.Scope)
		require.Equal(t, store.BudgetSettledEstimate, record.CostAccounting.Budget.Settlement)
	})

	t.Run("immediate_dispatch_budget_refusal_preserves_budget_report", func(t *testing.T) {
		panelServer := newPanelServer(t)
		defer panelServer.Close()

		router, recorder := newConfiguredFusionStreamingRouter(t, panelServer.URL, "vllm", "          api_key: sk-judge-secret")
		cfg := router.Config
		cfg.Budgets = config.BudgetsConfig{Run: &config.RunBudget{Limit: 0.01}}
		judgeParams := cfg.ModelConfig["judge"]
		judgeParams.Pricing = config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 1000}
		judgeParams.MaxOutputTokens = 1000
		cfg.ModelConfig["judge"] = judgeParams

		decision := config.Decision{
			Name: "fusion-budget-refused",
			Algorithm: &config.AlgorithmConfig{
				Type:   config.DecisionAlgorithmFusion,
				Budget: &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3},
				Fusion: &config.FusionAlgorithmConfig{
					Model:          "judge",
					AnalysisModels: []string{"panel-a", "panel-b"},
					AnalysisMode:   config.FusionAnalysisModeNone,
				},
			},
		}
		cfg.Decisions = []config.Decision{decision}

		replayConfig := config.DefaultRouterReplayPluginConfig()
		request := testNeutralRequest("router-entrypoint", "refuse my final synthesis")
		request.Stream = true
		ctx := withSelectedDecision(&RequestContext{
			RequestID:                "req-dispatch-budget-refused",
			Headers:                  map[string]string{headers.AuthzUserID: "budget-user", "x-claude-code-session-id": t.Name() + "-refused"},
			TraceContext:             context.Background(),
			SourceFormat:             llmprotocol.OpenAIChatV1,
			SemanticRequest:          request,
			RequestModel:             "router-entrypoint",
			ExpectStreamingResponse:  true,
			RouterReplayRecorder:     recorder,
			RouterReplayPluginConfig: &replayConfig,
		}, &decision)

		resp, err := router.handleLooperExecution(ctx.TraceContext, request, &decision, ctx)
		require.NoError(t, err)
		require.NotNil(t, resp.GetImmediateResponse())
		require.EqualValues(t, http.StatusTooManyRequests, resp.GetImmediateResponse().GetStatus().GetCode())
		router.finishRequestSpend(ctx)

		record, ok := recorder.GetRecord(ctx.RouterReplayID)
		require.True(t, ok)
		require.NotNil(t, record.TotalTokens)
		require.Equal(t, 30, *record.TotalTokens, "intermediate panel usage must still be recorded on refusal")
		require.NotNil(t, record.CostAccounting)
		require.NotNil(t, record.CostAccounting.Budget, "immediate dispatch budget refusal must preserve CostAccounting.Budget")
		require.Equal(t, "run", record.CostAccounting.Budget.Scope)
	})
}

func TestLooperStreaming_StandaloneResponsePhaseErrorAndPanicSettleUsage(t *testing.T) {
	for _, tc := range []struct {
		name  string
		panic bool
	}{
		{name: "phase_error", panic: false},
		{name: "phase_panic", panic: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var req struct {
					Model string `json:"model"`
				}
				if !decodeTestJSON(t, w, r, &req) {
					return
				}
				writeScriptedCompletion(w, req.Model, "panel "+req.Model, false, 1, false)
			}))
			defer server.Close()

			router := newStandaloneStreamingRouter(t, server.URL, `
modelRefs: [{model: model-a}, {model: model-b}, {model: judge}]
plugins:
  - type: router_replay
    configuration:
      enabled: true
algorithm:
  type: fusion
  budget: {deadline: 2s, max_calls: 3}
  fusion:
    model: judge
    analysis_models: [model-a, model-b]
    analysis_mode: one_call
    max_concurrent: 2
    min_successful_responses: 2
`)

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			session := router.newRoutingSession(ctx, nil)
			header := routing.Header{
				{Name: ":method", Value: "POST"},
				{Name: ":path", Value: "/v1/chat/completions"},
				{Name: ":authority", Value: "router"},
				{Name: ":scheme", Value: "http"},
				{Name: "content-type", Value: "application/json"},
				{Name: "x-request-id", Value: "req-standalone-" + tc.name},
			}
			_, err := session.RequestHeaders(header, false)
			require.NoError(t, err)
			_, err = session.RequestBody([]byte(looperClientStreamed), true)
			require.NoError(t, err)
			require.True(t, session.ctx.LooperStreamingActive)
			require.False(t, session.ctx.LooperUsageSettled)
			require.NotEmpty(t, session.ctx.RouterReplayID)
			require.Greater(t, session.ctx.LooperIntermediateUsage.TotalTokens, int64(0))

			_, phaseErr := session.phase(func() (*ext_proc.ProcessingResponse, error) {
				if tc.panic {
					panic("simulated standalone response phase panic")
				}
				return nil, errors.New("simulated standalone response phase error")
			}, func(*ext_proc.ProcessingResponse) {})
			require.Error(t, phaseErr)
			session.Close(phaseErr)

			require.True(t, session.ctx.LooperUsageSettled, "standalone response phase failure must settle intermediate Looper usage")
			require.NotNil(t, session.ctx.RouterReplayRecorder)
			record, ok := session.ctx.RouterReplayRecorder.GetRecord(session.ctx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
			require.NotNil(t, record.TotalTokens, "settled intermediate panel tokens must be persisted in Replay")
			require.Equal(t, int(session.ctx.LooperIntermediateUsage.TotalTokens), *record.TotalTokens)
		})
	}
}

func TestLooperStreaming_BudgetDoesNotWidenUnsetProviderTotalTimeout(t *testing.T) {
	t.Run("unset provider with 30s gateway listener is not widened by 60s budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				APIServer: config.APIServer{
					Listeners: []config.Listener{{Name: "fast", Timeout: "30s"}},
				},
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{"judge": {}},
				},
			},
		}
		ctx := &RequestContext{
			GatewayListener:       "fast",
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(60 * time.Second),
		}
		require.Nil(t, router.effectiveCallReliability(ctx))
	})

	t.Run("unset provider with 30s gateway listener is tightened by 10s budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				APIServer: config.APIServer{
					Listeners: []config.Listener{{Name: "fast", Timeout: "30s"}},
				},
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{"judge": {}},
				},
			},
		}
		ctx := &RequestContext{
			GatewayListener:       "fast",
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(10 * time.Second),
		}
		override := router.effectiveCallReliability(ctx)
		require.NotNil(t, override)
		require.NotNil(t, override.TotalTimeout)
		require.LessOrEqual(t, *override.TotalTimeout, 10*time.Second)
	})

	t.Run("unset provider with no listeners is not widened past default 300s by 10m budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{"judge": {}},
				},
			},
		}
		ctx := &RequestContext{
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(10 * time.Minute),
		}
		require.Nil(t, router.effectiveCallReliability(ctx))
	})

	t.Run("unset provider with standalone 30s listener is not widened by 60s budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				APIServer: config.APIServer{
					Listeners: []config.Listener{{Name: "http", Timeout: "30s"}},
				},
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{"judge": {}},
				},
			},
		}
		ctx := &RequestContext{
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(60 * time.Second),
		}
		require.Nil(t, router.effectiveCallReliability(ctx))
	})

	t.Run("explicit 0s provider timeout is still tightened by 10m budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				APIServer: config.APIServer{
					Listeners: []config.Listener{{Name: "fast", Timeout: "30s"}},
				},
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{
						"judge": {Reliability: config.ProviderReliability{TotalTimeout: "0s"}},
					},
				},
			},
		}
		ctx := &RequestContext{
			GatewayListener:       "fast",
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(10 * time.Minute),
		}
		override := router.effectiveCallReliability(ctx)
		require.NotNil(t, override)
		require.NotNil(t, override.TotalTimeout)
		require.Greater(t, *override.TotalTimeout, 9*time.Minute)
		require.LessOrEqual(t, *override.TotalTimeout, 10*time.Minute)
	})

	t.Run("explicit 0s listener timeout with unset provider is still tightened by 10m budget", func(t *testing.T) {
		router := &OpenAIRouter{
			Config: &config.RouterConfig{
				APIServer: config.APIServer{
					Listeners: []config.Listener{{Name: "unlimited", Timeout: "0s"}},
				},
				BackendModels: config.BackendModels{
					ModelConfig: map[string]config.ModelParams{"judge": {}},
				},
			},
		}
		ctx := &RequestContext{
			GatewayListener:       "unlimited",
			LooperStreamingActive: true,
			LooperTargetModel:     "judge",
			VSRSelectedModel:      "judge",
			looperBudgetDeadline:  time.Now().Add(10 * time.Minute),
		}
		override := router.effectiveCallReliability(ctx)
		require.NotNil(t, override)
		require.NotNil(t, override.TotalTimeout)
		require.Greater(t, *override.TotalTimeout, 9*time.Minute)
		require.LessOrEqual(t, *override.TotalTimeout, 10*time.Minute)
	})
}
