package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func TestUpstreamSpanCarriesGenAIAttributes(t *testing.T) {
	for _, tc := range []struct {
		name         string
		backend      llmprotocol.WireFormat
		providerType string
		providerName string
	}{
		{name: "openai_chat", backend: llmprotocol.OpenAIChatV1, providerType: "openai", providerName: "openai"},
		{name: "openai_responses", backend: llmprotocol.OpenAIResponsesV1, providerType: "openai", providerName: "openai"},
		{name: "anthropic_messages", backend: llmprotocol.AnthropicMessagesV1, providerType: "anthropic", providerName: "anthropic"},
		{name: "azure_openai", backend: llmprotocol.OpenAIChatV1, providerType: "azure-openai", providerName: "azure.ai.openai"},
		{name: "bedrock", backend: llmprotocol.OpenAIChatV1, providerType: "bedrock", providerName: "aws.bedrock"},
		{name: "self_hosted_vllm", backend: llmprotocol.OpenAIChatV1, providerType: "vllm", providerName: "vllm"},
	} {
		for _, streaming := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/streaming=%t", tc.name, streaming), func(t *testing.T) {
				attrs, logicalModel := exportedUpstreamSpanAttributes(t, tc.backend, tc.providerType, streaming)

				require.Equal(t, "chat", attrs["gen_ai.operation.name"].AsString())
				require.Equal(t, tc.providerName, attrs["gen_ai.provider.name"].AsString())
				require.Equal(t, "provider-model", attrs["gen_ai.request.model"].AsString())
				require.Equal(t, int64(2), attrs["gen_ai.usage.input_tokens"].AsInt64())
				require.Equal(t, int64(1), attrs["gen_ai.usage.output_tokens"].AsInt64())
				responseModel, hasResponseModel := attrs["gen_ai.response.model"]
				require.True(t, hasResponseModel, "every answered request names the model that answered")
				require.Equal(t, "source-model", responseModel.AsString())

				require.Equal(t, logicalModel, attrs[tracing.AttrModelName].AsString())
				require.Equal(t, "127.0.0.1:8000", attrs[tracing.AttrEndpointAddress].AsString())
			})
		}
	}
}

// TestCompleteSemanticStreamSettlesAStreamThatNeverStarted pins the settle path
// for a response body whose stream state was never created: an unsupported
// source format never builds one, and settling must not read through it.
func TestCompleteSemanticStreamSettlesAStreamThatNeverStarted(t *testing.T) {
	router, _ := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	ctx := &RequestContext{Headers: map[string]string{}, SourceFormat: "bogus/v0", RequestID: "unstarted-stream"}

	require.NotPanics(t, func() {
		require.Nil(t, router.completeSemanticStream(ctx, nil))
	})
	require.True(t, ctx.StreamingComplete)
	require.True(t, ctx.StreamingAborted)
}

// exportedUpstreamSpanAttributes dispatches one request and feeds the
// provider's response through the same ExtProc handlers Process uses, then
// returns the attributes of the upstream span the SDK exported.
func exportedUpstreamSpanAttributes(
	t *testing.T,
	backend llmprotocol.WireFormat,
	providerType string,
	streaming bool,
) (map[string]attribute.Value, string) {
	t.Helper()
	exporter := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	previous := otel.GetTracerProvider()
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		_ = provider.Shutdown(context.Background())
		otel.SetTracerProvider(previous)
	})

	router, logicalModel := routingTestRouterForFormat(backend)
	profile := router.Config.ProviderProfiles["provider"]
	profile.Type = providerType
	router.Config.ProviderProfiles["provider"] = profile
	ctx := &RequestContext{
		Headers: map[string]string{}, SourceFormat: llmprotocol.OpenAIChatV1,
		RequestID: "genai-trace-request", StartTime: time.Now(),
	}
	ctx.TraceContext, ctx.RequestSpan = tracing.StartSpan(t.Context(), tracing.SpanRequest)
	clientBody := fmt.Sprintf(`{"model":"virtual","messages":[{"role":"user","content":"hello"}],"stream":%t}`, streaming)
	request, immediate := router.prepareProtocolRequest([]byte(clientBody), ctx)
	require.Nil(t, immediate)
	_, err := router.handleSpecifiedModelRouting(request, logicalModel, "", ctx)
	require.NoError(t, err)

	contentType, providerBody := "application/json", extProcResponseFixture(backend)
	if streaming {
		contentType, providerBody = "text/event-stream", extProcStreamFixture(backend)
	}
	stream := NewMockStream(nil)
	require.NoError(t, router.processResponseHeaders(stream, &ext_proc.ProcessingRequest{}, looperTransportHeaders(200, contentType), ctx))
	require.NoError(t, router.processResponseBody(stream, &ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: providerBody, EndOfStream: true},
	}, ctx))

	for _, span := range exporter.GetSpans() {
		if span.Name != tracing.SpanUpstreamRequest {
			continue
		}
		attrs := make(map[string]attribute.Value, len(span.Attributes))
		for _, attr := range span.Attributes {
			attrs[string(attr.Key)] = attr.Value
		}
		return attrs, logicalModel
	}
	t.Fatalf("upstream span was not exported; got %d spans", len(exporter.GetSpans()))
	return nil, ""
}

func TestStreamedLooperUpstreamSpanReportsCallUsageOnly(t *testing.T) {
	panelUsageByModel := map[string]struct{ prompt, completion int64 }{
		"panel-a": {prompt: 100, completion: 10},
		"panel-b": {prompt: 200, completion: 20},
		"panel-c": {prompt: 300, completion: 30},
	}

	for _, tc := range []struct {
		name        string
		contentType string
		body        []byte
		wantUsage   bool
		wantReplay  bool
	}{
		{
			name:        "streamed_judge_with_usage",
			contentType: "text/event-stream",
			body: []byte(
				"data: {\"id\":\"chatcmpl-judge-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"provider/judge-v2\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Synthesized answer\"},\"finish_reason\":null}]}\n\n" +
					"data: {\"id\":\"chatcmpl-judge-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"provider/judge-v2\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
					"data: {\"id\":\"chatcmpl-judge-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"provider/judge-v2\",\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":50,\"total_tokens\":1050}}\n\n" +
					"data: [DONE]\n\n",
			),
			wantUsage:  true,
			wantReplay: true,
		},
		{
			name:        "streamed_judge_without_usage",
			contentType: "text/event-stream",
			body: []byte(
				"data: {\"id\":\"chatcmpl-judge-2\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"provider/judge-v2\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Synthesized answer\"},\"finish_reason\":null}]}\n\n" +
					"data: {\"id\":\"chatcmpl-judge-2\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"provider/judge-v2\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
					"data: [DONE]\n\n",
			),
			wantUsage:  false,
			wantReplay: false,
		},
		{
			name:        "buffered_response_on_streamed_looper",
			contentType: "application/json",
			body: []byte(
				`{"id":"chatcmpl-judge-3","object":"chat.completion","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"message":{"role":"assistant","content":"Synthesized answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1000,"completion_tokens":50,"total_tokens":1050}}`,
			),
			wantUsage:  true,
			wantReplay: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			panelServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Model string `json:"model"`
				}
				require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
				panelUsage, ok := panelUsageByModel[request.Model]
				require.True(t, ok, "unexpected panel model %q", request.Model)
				writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
					"index": 0,
					"message": map[string]interface{}{
						"role":    "assistant",
						"content": "Analysis from " + request.Model,
					},
					"finish_reason": "stop",
				}}, map[string]int64{
					"prompt_tokens":     panelUsage.prompt,
					"completion_tokens": panelUsage.completion,
					"total_tokens":      panelUsage.prompt + panelUsage.completion,
				})
			}))
			defer panelServer.Close()

			exporter := tracetest.NewInMemoryExporter()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
			previous := otel.GetTracerProvider()
			otel.SetTracerProvider(provider)
			t.Cleanup(func() {
				_ = provider.Shutdown(context.Background())
				otel.SetTracerProvider(previous)
			})

			cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: judge
  models:
    - name: panel-a
      provider_model_id: provider/panel-a
      api_format: openai
      backend_refs:
        - provider: vllm
          endpoint: ` + panelServer.URL + `
          api_key: sk-panel-a
    - name: panel-b
      provider_model_id: provider/panel-b
      api_format: openai
      backend_refs:
        - provider: vllm
          endpoint: ` + panelServer.URL + `
          api_key: sk-panel-b
    - name: panel-c
      provider_model_id: provider/panel-c
      api_format: openai
      backend_refs:
        - provider: vllm
          endpoint: ` + panelServer.URL + `
          api_key: sk-panel-c
    - name: judge
      provider_model_id: provider/judge-v2
      api_format: openai
      backend_refs:
        - provider: vllm
          endpoint: ` + panelServer.URL + `
          api_key: sk-judge-secret
recipes:
  - name: default
`))
			require.NoError(t, err)
			enabled := true
			cfg.Looper.Streaming.Enabled = &enabled
			cfg.ClearRouteCache = true
			cfg.Looper.Endpoint = panelServer.URL

			recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
			replayConfig := config.DefaultRouterReplayPluginConfig()
			router := &OpenAIRouter{
				Config:             cfg,
				CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
				ReplayRecorder:     recorder,
			}

			request := testNeutralRequest("router-entrypoint", "Compare approaches")
			request.Stream = true
			ctx := &RequestContext{
				RequestID:                "req-looper-upstream-span-" + tc.name,
				Headers:                  map[string]string{},
				SourceFormat:             llmprotocol.OpenAIChatV1,
				SemanticRequest:          request,
				ExpectStreamingResponse:  true,
				RouterReplayRecorder:     recorder,
				RouterReplayPluginConfig: &replayConfig,
				StartTime:                time.Now(),
			}
			ctx.TraceContext, ctx.RequestSpan = tracing.StartSpan(t.Context(), tracing.SpanRequest)

			decision := &config.Decision{
				Name: "fusion-stream-trace",
				Algorithm: &config.AlgorithmConfig{
					Type: config.DecisionAlgorithmFusion,
					Fusion: &config.FusionAlgorithmConfig{
						Model:          "judge",
						AnalysisModels: []string{"panel-a", "panel-b", "panel-c"},
						AnalysisMode:   config.FusionAnalysisModeNone,
					},
				},
			}
			ctx.VSRSelectedDecision = decision
			ctx.VSRSelectedDecisionName = decision.Name

			reqResp, err := router.handleLooperExecution(t.Context(), request, decision, ctx)
			require.NoError(t, err)
			require.Nil(t, reqResp.GetImmediateResponse())
			require.True(t, ctx.LooperStreamingActive)
			require.Equal(t, int64(600), ctx.LooperIntermediateUsage.PromptTokens)
			require.Equal(t, int64(60), ctx.LooperIntermediateUsage.CompletionTokens)

			stream := NewMockStream(nil)
			require.NoError(t, router.processResponseHeaders(stream, &ext_proc.ProcessingRequest{}, looperTransportHeaders(200, tc.contentType), ctx))
			require.NoError(t, router.processResponseBody(stream, &ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: tc.body, EndOfStream: true},
			}, ctx))

			var attrs map[string]attribute.Value
			for _, span := range exporter.GetSpans() {
				if span.Name != tracing.SpanUpstreamRequest {
					continue
				}
				attrs = make(map[string]attribute.Value, len(span.Attributes))
				for _, attr := range span.Attributes {
					attrs[string(attr.Key)] = attr.Value
				}
				break
			}
			require.NotNil(t, attrs, "upstream span was not exported; got %d spans", len(exporter.GetSpans()))
			require.Equal(t, "provider/judge-v2", attrs["gen_ai.response.model"].AsString())

			if tc.wantUsage {
				require.Equal(t, int64(1000), attrs["gen_ai.usage.input_tokens"].AsInt64())
				require.Equal(t, int64(50), attrs["gen_ai.usage.output_tokens"].AsInt64())
			} else {
				_, hasInput := attrs["gen_ai.usage.input_tokens"]
				_, hasOutput := attrs["gen_ai.usage.output_tokens"]
				require.False(t, hasInput, "missing judge usage must not emit gen_ai.usage.input_tokens")
				require.False(t, hasOutput, "missing judge usage must not emit gen_ai.usage.output_tokens")
			}

			if tc.wantReplay {
				record, ok := recorder.GetRecord(ctx.RouterReplayID)
				require.True(t, ok)
				require.NotNil(t, record.PromptTokens)
				require.NotNil(t, record.CompletionTokens)
				require.NotNil(t, record.TotalTokens)
				require.Equal(t, 1600, *record.PromptTokens)
				require.Equal(t, 110, *record.CompletionTokens)
				require.Equal(t, 1710, *record.TotalTokens)
			}
		})
	}
}
