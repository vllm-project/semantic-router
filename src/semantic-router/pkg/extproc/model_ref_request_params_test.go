//go:build !windows

package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

func TestGatewayModelRefRequestParamsPrimaryDefaultsAndCallerOverride(t *testing.T) {
	gemmaBackend, gemmaSrv := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: gemma4}
  models:
    - name: gemma4
      context_window_size: 8192
      max_output_tokens: 1024
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: chat
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs:
          - model: gemma4
            request_params:
              default_max_tokens: auto
              temperature: 1.0
              top_p: 0.95
              top_k: 64
        plugins:
          - type: request_params
            configuration:
              temperature: 0.4
              presence_penalty: 1.2
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`, strings.TrimPrefix(gemmaSrv.URL, "http://"))

	cfg, err := config.ParseYAMLBytes([]byte(doc))
	require.NoError(t, err)
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	router := newParityRouter(t, cfg)

	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			handler, err := gateway.NewHandler(gateway.Options{
				Listener: "public",
				Serving:  gateway.Static(gateway.Serving{Engine: adapter(router), Upstream: pools}),
			})
			require.NoError(t, err)

			// 1. Caller omits sampling and max_tokens -> ModelRef overrides decision temperature (1.0 vs 0.4),
			// inherits decision presence_penalty (1.2), and computes auto max_tokens.
			req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"hello"}]}`))
			req1.Header.Set("Content-Type", "application/json")
			w1 := httptest.NewRecorder()
			handler.ServeHTTP(w1, req1)
			require.Equal(t, http.StatusOK, w1.Code, w1.Body.String())

			calls := gemmaBackend.ownCalls()
			require.Len(t, calls, 1)
			require.NotNil(t, calls[0].Sampling.Temperature)
			require.InDelta(t, 1.0, *calls[0].Sampling.Temperature, 1e-6)
			require.NotNil(t, calls[0].Sampling.TopP)
			require.InDelta(t, 0.95, *calls[0].Sampling.TopP, 1e-6)
			require.NotNil(t, calls[0].Sampling.TopK)
			require.Equal(t, int64(64), *calls[0].Sampling.TopK)
			require.NotNil(t, calls[0].Sampling.PresencePenalty)
			require.InDelta(t, 1.2, *calls[0].Sampling.PresencePenalty, 1e-6)
			require.NotNil(t, calls[0].Sampling.MaxOutputTokens)
			require.Equal(t, int64(1024), *calls[0].Sampling.MaxOutputTokens)

			// 2. Caller explicitly sends temperature=0.2 -> preserved over default.
			req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","temperature":0.2,"messages":[{"role":"user","content":"hello"}]}`))
			req2.Header.Set("Content-Type", "application/json")
			w2 := httptest.NewRecorder()
			handler.ServeHTTP(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())

			calls2 := gemmaBackend.ownCalls()
			require.Len(t, calls2, 1)
			require.NotNil(t, calls2[0].Sampling.Temperature)
			require.InDelta(t, 0.2, *calls2[0].Sampling.Temperature, 1e-6)
			require.NotNil(t, calls2[0].Sampling.TopP)
			require.InDelta(t, 0.95, *calls2[0].Sampling.TopP, 1e-6)
		})
	}
}

func TestFinalAdmissionRestoresCallerSnapshotAndAppliesAlternateModelRefRequestParams(t *testing.T) {
	small, first := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	wide, second := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: small}
  models:
    - name: small
      context_window_size: 64
      max_output_tokens: 32
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
    - name: wide
      context_window_size: 4096
      max_output_tokens: 2048
      backend_refs: [{name: alternate, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: chat
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs:
          - model: small
            request_params:
              blocked_params: [min_p]
              max_tokens_limit: 16
              temperature: 0.1
              top_k: 10
          - model: wide
            request_params:
              default_max_tokens: auto
              temperature: 1.0
              top_p: 0.95
              top_k: 64
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`, strings.TrimPrefix(first.URL, "http://"), strings.TrimPrefix(second.URL, "http://"))

	cfg, err := config.ParseYAMLBytes([]byte(doc))
	require.NoError(t, err)
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	router := newParityRouter(t, cfg)

	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			handler, err := gateway.NewHandler(gateway.Options{
				Listener: "public",
				Serving:  gateway.Static(gateway.Serving{Engine: adapter(router), Upstream: pools}),
			})
			require.NoError(t, err)

			// Prompt overflows small's 64-token context window, forcing admission to reselect wide.
			// Caller passed min_p=0.08 and max_tokens=500; small would have blocked min_p, capped max_tokens to 16,
			// and defaulted temperature=0.1 / top_k=10. Wide must receive caller's min_p=0.08, max_tokens=500,
			// and wide's own defaults temperature=1.0, top_p=0.95, top_k=64!
			longPrompt := strings.Repeat("quantum ", 80)
			body := fmt.Sprintf(`{"model":"auto","min_p":0.08,"max_tokens":500,"messages":[{"role":"user","content":%q}]}`, longPrompt)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			handler.ServeHTTP(w, req)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())

			require.Empty(t, small.ownCalls())
			calls := wide.ownCalls()
			require.Len(t, calls, 1)
			require.Equal(t, "wide", calls[0].Model)
			require.NotNil(t, calls[0].Sampling.MinP, "caller min_p should be restored after small blocked it")
			require.InDelta(t, 0.08, *calls[0].Sampling.MinP, 1e-6)
			require.NotNil(t, calls[0].Sampling.MaxOutputTokens, "caller max_tokens=500 should be restored after small capped to 16")
			require.Equal(t, int64(500), *calls[0].Sampling.MaxOutputTokens)
			require.NotNil(t, calls[0].Sampling.Temperature)
			require.InDelta(t, 1.0, *calls[0].Sampling.Temperature, 1e-6)
			require.NotNil(t, calls[0].Sampling.TopP)
			require.InDelta(t, 0.95, *calls[0].Sampling.TopP, 1e-6)
			require.NotNil(t, calls[0].Sampling.TopK)
			require.Equal(t, int64(64), *calls[0].Sampling.TopK)
		})
	}
}

func TestFallbackRestoresCallerSnapshotAppliesCandidateRequestParamsAndPreservesToolsPlugin(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	router, cfg := setupFallbackTestRouter(t, policy)
	cfg.ModelConfig["model-primary"] = config.ModelParams{
		PreferredEndpoints: []string{"backend-primary"},
		APIFormat:          "openai.chat.v1",
		ContextWindowSize:  8192,
		MaxOutputTokens:    512,
	}
	cfg.ModelConfig["model-fallback-1"] = config.ModelParams{
		PreferredEndpoints: []string{"backend-fallback-1"},
		APIFormat:          "openai.chat.v1",
		ContextWindowSize:  16384,
		MaxOutputTokens:    4096,
	}
	cfg.ProviderProfiles["prof-vllm"] = config.ProviderProfile{Type: "vllm", BaseURL: "http://127.0.0.1:8002"}
	cfg.VLLMEndpoints[1].ProviderProfileName = "prof-vllm"

	primaryTemp := 1.0
	primaryTopK := int64(64)
	primaryCap := 128
	fallbackTemp := 0.6
	fallbackTopP := 0.8
	fallbackPresence := 1.5

	primaryRef := config.ModelRef{
		Model: "model-primary",
		RequestParams: &config.RequestParamsPluginConfig{
			BlockedParams:  []string{"min_p"},
			MaxTokensLimit: &primaryCap,
			Temperature:    &primaryTemp,
			TopK:           &primaryTopK,
		},
	}
	fallbackRef := config.ModelRef{
		Model: "model-fallback-1",
		RequestParams: &config.RequestParamsPluginConfig{
			DefaultMaxTokens: config.FixedOutputTokenDefault(2048),
			Temperature:      &fallbackTemp,
			TopP:             &fallbackTopP,
			PresencePenalty:  &fallbackPresence,
		},
	}
	decision := &config.Decision{
		Name:      "chat_fallback_decision",
		ModelRefs: []config.ModelRef{primaryRef, fallbackRef},
	}

	req := testNeutralRequest("model-primary", "Explain quantum computing")
	callerMinP := 0.05
	req.Sampling.MinP = &callerMinP
	// Simulate caller originally sent 2 tools, and applyToolsPlugin narrowed them to 1 tool ("search") before snapshot.
	req.Tools = []llmprotocol.Tool{{Name: "search", Description: "Search web", InputSchema: json.RawMessage(`{"type":"object"}`)}}

	ctx := &RequestContext{
		RequestID:               "req_fallback_rp_001",
		RequestModel:            "auto",
		VSRSelectedModel:        "model-primary",
		VSRSelectedCandidate:    &primaryRef,
		VSRSelectedDecision:     decision,
		VSRSelectedDecisionName: decision.Name,
		VSREligibleModelRefs:    []config.ModelRef{primaryRef, fallbackRef},
		SourceFormat:            llmprotocol.OpenAIChatV1,
		TargetFormat:            llmprotocol.OpenAIChatV1,
		SemanticRequest:         req,
		UpstreamStatusCode:      http.StatusServiceUnavailable,
	}

	// Run primary request_params policy (captures snapshot, blocks min_p, defaults temp=1.0 & top_k=64).
	changed, err := router.applyDispatchRequestParamsForModel(req, "model-primary", ctx)
	require.NoError(t, err)
	require.True(t, changed)
	require.Nil(t, req.Sampling.MinP, "primary blocked min_p")
	require.InDelta(t, 1.0, *req.Sampling.Temperature, 1e-6)
	require.Equal(t, int64(64), *req.Sampling.TopK)

	var dispatchedWire map[string]any
	router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
		require.Equal(t, "model-fallback-1", model)
		require.NoError(t, json.Unmarshal(body, &dispatchedWire))
		return []byte(`{"id":"c1","object":"chat.completion","created":1,"model":"model-fallback-1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`), http.StatusOK, nil
	}

	resp := router.maybeExecuteFallback([]byte(`{"error":{"message":"503"}}`), true, ctx)
	require.NotNil(t, resp)
	require.NotNil(t, resp.GetImmediateResponse())

	// Verify fallback candidate received:
	// - Restored caller min_p = 0.05
	// - Cleared primary defaults (top_k must NOT leak from primary)
	// - Fallback defaults: temperature=0.6, top_p=0.8, presence_penalty=1.5, default_max_tokens=auto
	// - Preserved post-applyToolsPlugin tool ("search")
	require.InDelta(t, 0.05, dispatchedWire["min_p"], 1e-6)
	require.Nil(t, dispatchedWire["top_k"], "primary top_k default must not leak to fallback candidate")
	require.InDelta(t, 0.6, dispatchedWire["temperature"], 1e-6)
	require.InDelta(t, 0.8, dispatchedWire["top_p"], 1e-6)
	require.InDelta(t, 1.5, dispatchedWire["presence_penalty"], 1e-6)
	maxOut := dispatchedWire["max_completion_tokens"]
	if maxOut == nil {
		maxOut = dispatchedWire["max_tokens"]
	}
	require.InDelta(t, 2048.0, maxOut, 1e-6)
	toolsWire, ok := dispatchedWire["tools"].([]any)
	require.True(t, ok)
	require.Len(t, toolsWire, 1, "post-applyToolsPlugin tools must be preserved across fallback")
}

func TestGatewayRatingsPerModelRefSamplingDefaultsAndCallerOverride(t *testing.T) {
	backendA, srvA := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	backendB, srvB := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: model-a}
  models:
    - name: model-a
      context_window_size: 8192
      max_output_tokens: 1024
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
    - name: model-b
      context_window_size: 8192
      max_output_tokens: 1024
      backend_refs: [{name: secondary, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: ratings_panel
        priority: 1
        rules: {operator: AND, conditions: []}
        algorithm:
          type: ratings
          ratings: {max_concurrent: 2}
        modelRefs:
          - model: model-a
            request_params:
              temperature: 0.2
          - model: model-b
            request_params:
              temperature: 0.9
        plugins:
          - type: request_params
            configuration:
              temperature: 0.7
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`, strings.TrimPrefix(srvA.URL, "http://"), strings.TrimPrefix(srvB.URL, "http://"))

	cfg, err := config.ParseYAMLBytes([]byte(doc))
	require.NoError(t, err)
	router := newLooperRouter(t, cfg)
	pools := router.upstreamSet()

	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			handler, err := gateway.NewHandler(gateway.Options{
				Listener: "public",
				Serving:  gateway.Static(gateway.Serving{Engine: adapter(router), Upstream: pools}),
			})
			require.NoError(t, err)

			// 1. Caller omits temperature -> each Ratings hop receives its own ModelRef default (0.2 and 0.9) rather than the decision default (0.7).
			req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"compare"}]}`))
			req1.Header.Set("Content-Type", "application/json")
			w1 := httptest.NewRecorder()
			handler.ServeHTTP(w1, req1)
			require.Equal(t, http.StatusOK, w1.Code, w1.Body.String())

			callsA := backendA.ownCalls()
			require.Len(t, callsA, 1)
			require.NotNil(t, callsA[0].Sampling.Temperature)
			require.InDelta(t, 0.2, *callsA[0].Sampling.Temperature, 1e-6)

			callsB := backendB.ownCalls()
			require.Len(t, callsB, 1)
			require.NotNil(t, callsB[0].Sampling.Temperature)
			require.InDelta(t, 0.9, *callsB[0].Sampling.Temperature, 1e-6)

			// 2. Caller explicitly sets temperature: 0 -> both Ratings hops preserve explicit 0.
			req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","temperature":0,"messages":[{"role":"user","content":"compare"}]}`))
			req2.Header.Set("Content-Type", "application/json")
			w2 := httptest.NewRecorder()
			handler.ServeHTTP(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())

			callsA2 := backendA.ownCalls()
			require.Len(t, callsA2, 1)
			require.NotNil(t, callsA2[0].Sampling.Temperature)
			require.InDelta(t, 0.0, *callsA2[0].Sampling.Temperature, 1e-6)

			callsB2 := backendB.ownCalls()
			require.Len(t, callsB2, 1)
			require.NotNil(t, callsB2[0].Sampling.Temperature)
			require.InDelta(t, 0.0, *callsB2[0].Sampling.Temperature, 1e-6)
		})
	}
}
