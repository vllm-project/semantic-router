//go:build !windows

package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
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
              blocked_params: []
              temperature: 0.9
        plugins:
          - type: request_params
            configuration:
              blocked_params: [top_p]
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

			// 2. Caller explicitly sets temperature: 0 and top_p: 0.8 -> both Ratings hops preserve explicit temperature: 0,
			// while model-a inherits decision blocked_params ([top_p]) and model-b clears blocked_params ([]) so top_p: 0.8 survives.
			req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","temperature":0,"top_p":0.8,"messages":[{"role":"user","content":"compare"}]}`))
			req2.Header.Set("Content-Type", "application/json")
			w2 := httptest.NewRecorder()
			handler.ServeHTTP(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())

			callsA2 := backendA.ownCalls()
			require.Len(t, callsA2, 1)
			require.NotNil(t, callsA2[0].Sampling.Temperature)
			require.InDelta(t, 0.0, *callsA2[0].Sampling.Temperature, 1e-6)
			require.Nil(t, callsA2[0].Sampling.TopP)

			callsB2 := backendB.ownCalls()
			require.Len(t, callsB2, 1)
			require.NotNil(t, callsB2[0].Sampling.Temperature)
			require.InDelta(t, 0.0, *callsB2[0].Sampling.Temperature, 1e-6)
			require.NotNil(t, callsB2[0].Sampling.TopP)
			require.InDelta(t, 0.8, *callsB2[0].Sampling.TopP, 1e-6)
		})
	}
}

func TestGatewayRatingsPerModelRefDefaultMaxTokensWithAndWithoutDecisionDefault(t *testing.T) {
	backendA, srvA := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	backendB, srvB := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: model-a}
  models:
    - name: model-a
      capabilities: [chat]
      context_window_size: 8192
      max_output_tokens: 2048
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
    - name: model-b
      capabilities: [chat]
      context_window_size: 1100
      max_output_tokens: 2048
      backend_refs: [{name: secondary, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    signals:
      keywords:
        - name: with_decision
          operator: OR
          keywords: [with-decision-default]
    candidate_requirements:
      capabilities: declared
      context: known_limits
    decisions:
      - name: ratings_with_decision_default
        priority: 2
        rules:
          operator: AND
          conditions: [{type: keyword, name: with_decision}]
        algorithm:
          type: ratings
          ratings: {max_concurrent: 2}
        modelRefs:
          - model: model-a
            request_params:
              default_max_tokens: 128
          - model: model-b
            request_params:
              default_max_tokens: 1024
        plugins:
          - type: request_params
            configuration:
              default_max_tokens: 512
      - name: ratings_modelref_only_default
        priority: 1
        rules: {operator: AND, conditions: []}
        algorithm:
          type: ratings
          ratings: {max_concurrent: 2}
        modelRefs:
          - model: model-a
            request_params:
              default_max_tokens: 128
          - model: model-b
            request_params:
              default_max_tokens: 1024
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

			// 1. Decision default_max_tokens: 512 must not overwrite omitted caller max_tokens before hops run;
			// model-a receives 128 and model-b receives 1024.
			req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"with-decision-default compare"}]}`))
			req1.Header.Set("Content-Type", "application/json")
			w1 := httptest.NewRecorder()
			handler.ServeHTTP(w1, req1)
			require.Equal(t, http.StatusOK, w1.Code, w1.Body.String())

			callsA1 := backendA.ownCalls()
			require.Len(t, callsA1, 1)
			require.NotNil(t, callsA1[0].Sampling.MaxOutputTokens)
			require.Equal(t, int64(128), *callsA1[0].Sampling.MaxOutputTokens)

			callsB1 := backendB.ownCalls()
			require.Len(t, callsB1, 1)
			require.NotNil(t, callsB1[0].Sampling.MaxOutputTokens)
			require.Equal(t, int64(1024), *callsB1[0].Sampling.MaxOutputTokens)

			// 2. ModelRef-only default_max_tokens (no decision request_params plugin) under context: known_limits:
			// stage candidate validation sees each hop's effective output budget (128 and 1024) rather than nil.
			req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","messages":[{"role":"user","content":"modelref-only compare"}]}`))
			req2.Header.Set("Content-Type", "application/json")
			w2 := httptest.NewRecorder()
			handler.ServeHTTP(w2, req2)
			require.Equal(t, http.StatusOK, w2.Code, w2.Body.String())

			callsA2 := backendA.ownCalls()
			require.Len(t, callsA2, 1)
			require.NotNil(t, callsA2[0].Sampling.MaxOutputTokens)
			require.Equal(t, int64(128), *callsA2[0].Sampling.MaxOutputTokens)

			callsB2 := backendB.ownCalls()
			require.Len(t, callsB2, 1)
			require.NotNil(t, callsB2[0].Sampling.MaxOutputTokens)
			require.Equal(t, int64(1024), *callsB2[0].Sampling.MaxOutputTokens)
		})
	}
}

func TestModelRefRequestParamsPreviewAndMixedAutoProjectCandidateBeforeDemand(t *testing.T) {
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
		if req.URL.Path == "/v1/chat/completions/render" {
			_ = json.NewEncoder(w).Encode(map[string]any{
				"model":           body["model"],
				"token_ids":       make([]int, 100),
				"features":        nil,
				"sampling_params": map[string]any{"max_tokens": 1024},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-auto",
			"object":  "chat.completion",
			"created": 1700000000,
			"model":   body["model"],
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "stop"}},
		})
	}))
	t.Cleanup(first.Close)

	second := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var body map[string]any
		require.NoError(t, json.NewDecoder(req.Body).Decode(&body))
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":      "chatcmpl-fixed",
			"object":  "chat.completion",
			"created": 1700000000,
			"model":   body["model"],
			"choices": []map[string]any{{"index": 0, "message": map[string]any{"role": "assistant", "content": "ok"}, "finish_reason": "stop"}},
		})
	}))
	t.Cleanup(second.Close)

	doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: no-files}
  models:
    - name: no-files
      capabilities: [chat, tools]
      context_window_size: 4096
      max_output_tokens: 1024
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
    - name: auto-wide
      capabilities: [chat, tools]
      context_window_size: 4096
      max_output_tokens: 1024
      backend_refs: [{name: secondary, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    candidate_requirements:
      capabilities: declared
      context: known_limits
    decisions:
      - name: chat
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs:
          - model: no-files
            request_params:
              max_tokens_limit: 64
          - model: auto-wide
            request_params:
              default_max_tokens: auto
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`, strings.TrimPrefix(second.URL, "http://"), strings.TrimPrefix(first.URL, "http://"))

	cfg, err := config.ParseYAMLBytes([]byte(doc))
	require.NoError(t, err)
	cfg.AllowLossyTranslation = []string{llmprotocol.LossyFieldUnreadableFile}
	router := newLooperRouter(t, cfg)
	classifier, err := classification.NewClassifier(router.Config)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	router.Classifier = classifier

	service := services.NewClassificationService(classifier, router.Config)
	service.SetEvalModelSelector(router)

	// 1. Preview strict candidate filter projects no-files's request before DemandForRequest:
	// with LossyFieldUnreadableFile enabled, the file part in the tool result is projected to text,
	// so no-files (capabilities: [chat], without file_input) qualifies on its projected view.
	defaultMax64 := config.FixedOutputTokenDefault(64)
	previewDecision := &config.Decision{
		Name:      "preview-only",
		Priority:  1,
		Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmStatic},
		ModelRefs: []config.ModelRef{
			{Model: "no-files", RequestParams: &config.RequestParamsPluginConfig{DefaultMaxTokens: defaultMax64}},
		},
	}
	fileReq := &llmprotocol.Request{
		Model: "auto",
		Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "read the report"}}},
			{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{
				CallID:  "call_1",
				Content: []llmprotocol.Content{{Kind: llmprotocol.ContentFile, MediaType: "application/pdf", Data: "JVBERi0="}},
			}}}},
		},
	}
	evalSel := router.SelectModelForEval(services.EvalModelSelectionInput{
		Context:         context.Background(),
		SemanticRequest: fileReq,
		Recipe:          "default",
		Decision:        previewDecision,
		Query:           "read the report",
	})
	require.Equal(t, services.EvalSelectionSelected, evalSel.Status, evalSel.Reason)
	require.Equal(t, "no-files", evalSel.SelectedModel)

	// 2. Mixed auto-output decision: no-files has fixed default_max_tokens: 64 while auto-wide uses default_max_tokens: auto.
	// With an unreadable file on the request and LossyFieldUnreadableFile enabled, renderAutomaticCandidates must project
	// no-files's fixed-output view before DemandForRequest so no-files stays eligible and is selected as first candidate.
	mixedDecision := &config.Decision{
		Name:      "mixed-auto",
		Priority:  1,
		Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmStatic},
		ModelRefs: []config.ModelRef{
			{Model: "no-files", RequestParams: &config.RequestParamsPluginConfig{DefaultMaxTokens: defaultMax64}},
			{Model: "auto-wide", RequestParams: &config.RequestParamsPluginConfig{DefaultMaxTokens: &config.OutputTokenDefault{Auto: true}}},
		},
	}
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, fileReq)
	ctx.Routing.SelectRecipe(&router.Config.Recipes[0])
	ctx.VSRSelectedDecision = mixedDecision
	ctx.TraceContext = context.Background()
	require.NoError(t, router.prepareDecisionContextOverflow(ctx, "auto"))
	require.Contains(t, ctx.AutomaticCandidateDemands, selection.CandidateIdentity(config.ModelRef{Model: "no-files"}))
}

func TestModelRefRequestParamsMultiFactorPerCandidateOutputPricingAndSLO(t *testing.T) {
	doc := `version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: expensive-capped}
  models:
    - name: expensive-Uncapped
      context_window_size: 8192
      max_output_tokens: 4096
      pricing: {prompt_per_1m: 1, completion_per_1m: 100}
      backend_refs: [{name: primary, endpoint: 127.0.0.1:18080, protocol: http, provider: vllm}]
    - name: expensive-capped
      context_window_size: 8192
      max_output_tokens: 4096
      pricing: {prompt_per_1m: 1, completion_per_1m: 50}
      backend_refs: [{name: secondary, endpoint: 127.0.0.1:18081, protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: cost-routed
        priority: 1
        rules: {operator: AND, conditions: []}
        algorithm:
          type: multi_factor
          multi_factor:
            on_no_candidates: fail
            slo:
              max_cost_per_1m: 5.0
            weights:
              cost: 1.0
        modelRefs:
          - model: expensive-Uncapped
            request_params:
              default_max_tokens: 1000
          - model: expensive-capped
            request_params:
              max_tokens_limit: 1
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`
	cfg, err := config.ParseYAMLBytes([]byte(doc))
	require.NoError(t, err)
	router := newLooperRouter(t, cfg)
	classifier, err := classification.NewClassifier(router.Config)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	router.Classifier = classifier

	decisionCfg := &router.Config.Decisions[0]
	req := testNeutralRequest("auto", strings.Repeat("word ", 200))
	req.Sampling.MaxOutputTokens = llmprotocol.Int64(1000)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, req)
	ctx.VSRSelectedDecision = decisionCfg
	ctx.TraceContext = context.Background()

	// Live selection: expensive-Uncapped has 1000 output tokens (exceeds max_cost_per_1m: 5.0),
	// whereas expensive-capped caps output to 1 token via ModelRef request_params.max_tokens_limit
	// and stays under the SLO ceiling.
	_, _, _, selectedModel, err := router.finalizeDecisionEvaluation(
		&decision.DecisionResult{Decision: decisionCfg, Confidence: 1},
		"auto",
		req.Messages[0].Content[0].Text,
		ctx,
	)
	require.NoError(t, err)
	require.Equal(t, "expensive-capped", selectedModel)

	// Preview selection must make the same per-ModelRef cost & SLO decision.
	service := services.NewClassificationService(classifier, router.Config)
	service.SetEvalModelSelector(router)
	preview, err := service.ClassifyIntentForEval(context.Background(), services.IntentRequest{
		Model:     "auto",
		MaxTokens: json.RawMessage(`1000`),
		Messages: []services.IntentMessage{
			{Role: "user", Content: json.RawMessage(fmt.Sprintf("%q", req.Messages[0].Content[0].Text))},
		},
	})
	require.NoError(t, err)
	require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
	require.Equal(t, "expensive-capped", preview.SelectedModel)
}

func TestModelRefRequestParamsContextOverflowUsesCandidateDemandAndBudget(t *testing.T) {
	original := "HEAD instruction\n" + strings.Repeat(" padding", 5000) + "\nTAIL instruction"
	r, ctx := overflowFixture(t, original)
	model := ctx.VSRSelectedDecision.ModelRefs[0].Model
	params := r.Config.ModelConfig[model]
	params.ContextWindowSize = 4096
	params.MaxOutputTokens = 1024
	r.Config.ModelConfig[model] = params

	// Caller omits max_tokens, while the ModelRef sets default_max_tokens: 512.
	// prepareDecisionContextOverflow must validate and compute the input budget
	// using the candidate's 512-token output reserve rather than failing on an absent decision limit.
	ctx.SemanticRequest.Sampling.MaxOutputTokens = nil
	ctx.VSRSelectedDecision.ModelRefs[0].RequestParams = &config.RequestParamsPluginConfig{
		DefaultMaxTokens: config.FixedOutputTokenDefault(512),
	}

	name, _, _, selected, err := r.finalizeDecisionEvaluation(
		&decision.DecisionResult{Decision: ctx.VSRSelectedDecision, Confidence: 1},
		"vllm-sr/auto",
		original,
		ctx,
	)
	require.NoError(t, err)
	require.Equal(t, ctx.VSRSelectedDecision.Name, name)
	require.Equal(t, model, selected)
	require.Contains(t, ctx.SemanticRequest.Messages[0].Content[0].Text, "context omitted by route compression")

	// Also verify a Messages candidate under strict candidate_requirements when the ModelRef sets
	// an OpenAI-only optional sampling default (min_p: 0.05) alongside default_max_tokens: 512:
	// prepareDecisionContextOverflow must project the candidate request through the Anthropic codec
	// before DemandForRequest so min_p is dropped rather than disqualifying the candidate before compression.
	rMsg, ctxMsg := overflowFixture(t, original)
	msgModel := ctxMsg.VSRSelectedDecision.ModelRefs[0].Model
	msgParams := rMsg.Config.ModelConfig[msgModel]
	msgParams.ContextWindowSize = 4096
	msgParams.MaxOutputTokens = 1024
	msgParams.APIFormat = config.ClientProtocolAnthropic
	msgParams.Capabilities = []string{"chat"}
	rMsg.Config.ModelConfig[msgModel] = msgParams
	rMsg.Config.CandidateRequirements = &config.CandidateRequirements{
		Capabilities: config.CandidateCapabilitiesDeclared,
		Context:      config.CandidateContextKnownLimits,
	}
	minP := 0.05
	ctxMsg.SemanticRequest.Sampling.MaxOutputTokens = nil
	ctxMsg.VSRSelectedDecision.ModelRefs[0].RequestParams = &config.RequestParamsPluginConfig{
		DefaultMaxTokens: config.FixedOutputTokenDefault(512),
		MinP:             &minP,
	}

	nameMsg, _, _, selectedMsg, errMsg := rMsg.finalizeDecisionEvaluation(
		&decision.DecisionResult{Decision: ctxMsg.VSRSelectedDecision, Confidence: 1},
		"vllm-sr/auto",
		original,
		ctxMsg,
	)
	require.NoError(t, errMsg)
	require.Equal(t, ctxMsg.VSRSelectedDecision.Name, nameMsg)
	require.Equal(t, msgModel, selectedMsg)
	require.Contains(t, ctxMsg.SemanticRequest.Messages[0].Content[0].Text, "context omitted by route compression")
}

func TestModelRefRequestParamsMultiFactorLoRACandidatesKeepSeparateOutputBudgets(t *testing.T) {
	cheapRef := config.ModelRef{
		Model:    "shared-base",
		LoRAName: "lora-cheap",
		RequestParams: &config.RequestParamsPluginConfig{
			DefaultMaxTokens: config.FixedOutputTokenDefault(1),
		},
	}
	expensiveRef := config.ModelRef{
		Model:    "shared-base",
		LoRAName: "lora-expensive",
		RequestParams: &config.RequestParamsPluginConfig{
			DefaultMaxTokens: config.FixedOutputTokenDefault(1000),
		},
	}

	for _, tc := range []struct {
		name           string
		refs           []config.ModelRef
		decisionAuto   bool
		expectedOutput *int
	}{
		{name: "cheap_first", refs: []config.ModelRef{cheapRef, expensiveRef}},
		{name: "expensive_first", refs: []config.ModelRef{expensiveRef, cheapRef}},
		{name: "cheap_first_auto_decision", refs: []config.ModelRef{cheapRef, expensiveRef}, decisionAuto: true, expectedOutput: intPtr(1000)},
		{name: "expensive_first_auto_decision", refs: []config.ModelRef{expensiveRef, cheapRef}, decisionAuto: true, expectedOutput: intPtr(1000)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doc := `version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: shared-base}
  models:
    - name: shared-base
      context_window_size: 8192
      max_output_tokens: 4096
      pricing: {prompt_per_1m: 1, completion_per_1m: 50}
      loras:
        - name: lora-cheap
        - name: lora-expensive
      backend_refs: [{name: primary, endpoint: 127.0.0.1:18080, protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: lora-cost-routed
        priority: 1
        rules: {operator: AND, conditions: []}
        algorithm:
          type: multi_factor
          multi_factor:
            on_no_candidates: fail
            slo:
              max_cost_per_1m: 5.0
            weights:
              cost: 1.0
        modelRefs:
          - model: shared-base
            lora_name: lora-cheap
          - model: shared-base
            lora_name: lora-expensive
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`
			cfg, err := config.ParseYAMLBytes([]byte(doc))
			require.NoError(t, err)
			cfg.Decisions[0].ModelRefs = slices.Clone(tc.refs)
			cfg.Recipes[0].Profile.Decisions[0].ModelRefs = slices.Clone(tc.refs)
			if tc.expectedOutput != nil {
				cfg.Decisions[0].Algorithm.MultiFactor.ExpectedOutputTokens = tc.expectedOutput
				cfg.Recipes[0].Profile.Decisions[0].Algorithm.MultiFactor.ExpectedOutputTokens = tc.expectedOutput
			}
			if tc.decisionAuto {
				payload, payloadErr := config.NewStructuredPayload(&config.RequestParamsPluginConfig{
					DefaultMaxTokens: &config.OutputTokenDefault{Auto: true},
				})
				require.NoError(t, payloadErr)
				plugins := []config.DecisionPlugin{{Type: config.DecisionPluginRequestParams, Configuration: payload}}
				cfg.Decisions[0].Plugins = slices.Clone(plugins)
				cfg.Recipes[0].Profile.Decisions[0].Plugins = slices.Clone(plugins)
			}

			router := newLooperRouter(t, cfg)
			classifier, err := classification.NewClassifier(router.Config)
			require.NoError(t, err)
			t.Cleanup(func() { _ = classifier.Close() })
			router.Classifier = classifier

			decisionCfg := &router.Config.Decisions[0]
			req := testNeutralRequest("auto", strings.Repeat("word ", 200))
			ctx := routingTestContext(llmprotocol.OpenAIChatV1, req)
			ctx.Routing.SelectRecipe(&router.Config.Recipes[0])
			ctx.VSRSelectedDecision = decisionCfg
			ctx.TraceContext = context.Background()
			if tc.decisionAuto {
				require.NoError(t, router.prepareDecisionContextOverflow(ctx, "auto"))
			}

			_, _, _, selectedModel, err := router.finalizeDecisionEvaluation(
				&decision.DecisionResult{Decision: decisionCfg, Confidence: 1},
				"auto",
				req.Messages[0].Content[0].Text,
				ctx,
			)
			require.NoError(t, err)
			require.Equal(t, "lora-cheap", selectedModel)

			service := services.NewClassificationService(classifier, router.Config)
			service.SetEvalModelSelector(router)
			preview, err := service.ClassifyIntentForEval(context.Background(), services.IntentRequest{
				Model: "auto",
				Messages: []services.IntentMessage{
					{Role: "user", Content: json.RawMessage(fmt.Sprintf("%q", req.Messages[0].Content[0].Text))},
				},
			})
			require.NoError(t, err)
			require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
			require.Equal(t, "lora-cheap", preview.SelectedModel)
		})
	}
}

func TestGatewayRatingsLoRAAndBaseModelRefStageParamsAndMaxNOverride(t *testing.T) {
	backendBase, srvBase := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	loraRef := config.ModelRef{
		Model:    "shared-base",
		LoRAName: "lora-override",
		RequestParams: &config.RequestParamsPluginConfig{
			DefaultMaxTokens: config.FixedOutputTokenDefault(128),
			MaxN:             intPtr(2),
		},
	}
	baseRef := config.ModelRef{
		Model: "shared-base",
	}

	for _, tc := range []struct {
		name string
		refs []config.ModelRef
	}{
		{name: "lora_then_base", refs: []config.ModelRef{loraRef, baseRef}},
		{name: "base_then_lora", refs: []config.ModelRef{baseRef, loraRef}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			doc := fmt.Sprintf(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: shared-base}
  models:
    - name: shared-base
      capabilities: [chat]
      context_window_size: 8192
      max_output_tokens: 2048
      loras:
        - name: lora-override
      backend_refs: [{name: primary, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    candidate_requirements:
      capabilities: declared
      context: known_limits
    decisions:
      - name: ratings_lora_and_base
        priority: 1
        rules: {operator: AND, conditions: []}
        algorithm:
          type: ratings
          ratings: {max_concurrent: 2}
        modelRefs:
          - model: shared-base
            lora_name: lora-override
          - model: shared-base
        plugins:
          - type: request_params
            configuration:
              default_max_tokens: 512
              max_n: 1
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`, strings.TrimPrefix(srvBase.URL, "http://"))

			cfg, err := config.ParseYAMLBytes([]byte(doc))
			require.NoError(t, err)
			cfg.Decisions[0].ModelRefs = slices.Clone(tc.refs)
			cfg.Recipes[0].Profile.Decisions[0].ModelRefs = slices.Clone(tc.refs)

			router := newLooperRouter(t, cfg)
			pools := router.upstreamSet()

			for mode, adapter := range looperAdapters {
				t.Run(mode, func(t *testing.T) {
					_ = backendBase.ownCalls()
					handler, err := gateway.NewHandler(gateway.Options{
						Listener: "public",
						Serving:  gateway.Static(gateway.Serving{Engine: adapter(router), Upstream: pools}),
					})
					require.NoError(t, err)

					req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"auto","n":2,"messages":[{"role":"user","content":"compare"}]}`))
					req.Header.Set("Content-Type", "application/json")
					w := httptest.NewRecorder()
					handler.ServeHTTP(w, req)
					require.Equal(t, http.StatusOK, w.Code, w.Body.String())

					calls := backendBase.ownCalls()
					require.Len(t, calls, 2)
					byModel := make(map[string]llmprotocol.Request, len(calls))
					for _, call := range calls {
						byModel[call.Model] = call
					}

					loraCall, ok := byModel["lora-override"]
					require.True(t, ok, "expected call for lora-override, got %+v", byModel)
					require.NotNil(t, loraCall.Sampling.MaxOutputTokens)
					require.Equal(t, int64(128), *loraCall.Sampling.MaxOutputTokens)
					require.NotNil(t, loraCall.CandidateCount)
					require.Equal(t, int64(2), *loraCall.CandidateCount)

					baseCall, ok := byModel["shared-base"]
					require.True(t, ok, "expected call for shared-base, got %+v", byModel)
					require.NotNil(t, baseCall.Sampling.MaxOutputTokens)
					require.Equal(t, int64(512), *baseCall.Sampling.MaxOutputTokens)
					require.NotNil(t, baseCall.CandidateCount)
					require.Equal(t, int64(1), *baseCall.CandidateCount)
				})
			}
		})
	}
}
