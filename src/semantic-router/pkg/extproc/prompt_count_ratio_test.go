package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func promptCountRatios(t *testing.T, model string) *dto.Histogram {
	t.Helper()
	var metric dto.Metric
	observer := metrics.PromptCountRatio.WithLabelValues(model, string(contextCountProxy))
	require.NoError(t, observer.(prometheus.Metric).Write(&metric))
	return metric.GetHistogram()
}

// The ratio compares a request's count with the usage reported for that same
// request, so usage that covers another prompt is left out.
func TestPromptCountRatioComparesARequestWithItsOwnUsage(t *testing.T) {
	const model = "prompt-count-ratio"
	router := providerCacheUsageRouter(model)
	buffered, streamed := router.reportNonStreamingUsage, router.reportSemanticStreamingUsage
	dispatch := func(ctx *RequestContext) {
		_, err := router.encodeDispatchRequest(ctx)
		require.NoError(t, err)
	}
	for _, tc := range []struct {
		name     string
		report   func(*RequestContext, time.Duration, responseUsageMetrics)
		reported int
		change   func(*RequestContext)
		compared uint64
	}{
		{"a buffered answer", buffered, 1000, dispatch, 1},
		{"a streamed answer", streamed, 1000, dispatch, 1},
		{"a short prompt", buffered, 999, nil, 0},
		{"a fallback's answer", buffered, 1000, func(ctx *RequestContext) { ctx.ResponsePath = headers.ResponsePathFallback }, 0},
		{"a streaming Looper", streamed, 1000, func(ctx *RequestContext) { ctx.LooperStreamingActive = true }, 0},
		{"the usage of two calls", buffered, 1000, func(ctx *RequestContext) { ctx.usageAddsCalls = true }, 0},
		{"an output format held back", buffered, 1000, func(ctx *RequestContext) {
			ctx.SemanticRequest.OutputFormat.Schema = json.RawMessage(`{"type":"object"}`)
			ctx.structuredOutputPass = &structuredOutputPass{}
			dispatch(ctx)
		}, 0},
		{"tools a Chat backend does not get", buffered, 1000, func(ctx *RequestContext) {
			ctx.SemanticRequest.Tools = []llmprotocol.Tool{{Name: "lookup"}}
			ctx.SemanticRequest.ToolChoice.Mode = llmprotocol.ToolChoiceNone
			dispatch(ctx)
		}, 0},
		{"a conversation the provider holds", buffered, 1000, func(ctx *RequestContext) { ctx.SemanticRequest.PreviousResponseID = "resp_1" }, 0},
		{"a tool the provider runs", buffered, 1000, func(ctx *RequestContext) {
			ctx.SemanticRequest.Tools = []llmprotocol.Tool{{Kind: llmprotocol.ToolKindServer, Name: "web_search"}}
		}, 0},
		{"a prompt the provider may cut", buffered, 1000, func(ctx *RequestContext) { ctx.SemanticRequest.Truncation = llmprotocol.TruncationAuto }, 0},
		{"context edits", buffered, 1000, func(ctx *RequestContext) {
			ctx.SemanticRequest.ContextManagement = json.RawMessage(`{"edits":[{"type":"clear_tool_uses_20250919"}]}`)
		}, 0},
		{"context edits that keep everything", buffered, 1000, func(ctx *RequestContext) {
			ctx.SemanticRequest.ContextManagement = json.RawMessage(`{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]}`)
		}, 1},
		{"a request never sent", buffered, 1000, func(ctx *RequestContext) { ctx.RequestDemandSnapshots = ctx.RequestDemandSnapshots[:1] }, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := replayCostContext(model, model)
			ctx.SemanticRequest = testNeutralRequest(model, strings.Repeat("count these words ", 400))
			router.captureRequestDemand(ctx, requestDemandStagePostContext, ctx.SemanticRequest, model)
			router.captureRequestDemand(ctx, requestDemandStageProviderBound, ctx.SemanticRequest, model)
			counted := ctx.RequestDemandSnapshots[1].PromptTokens
			require.Greater(t, counted, minComparedPromptTokens)
			if tc.change != nil {
				tc.change(ctx)
			}
			before := promptCountRatios(t, model)
			tc.report(ctx, time.Second, responseUsageMetrics{
				promptTokens: tc.reported, promptTokensReported: true, completionTokens: 5, completionTokensReported: true,
			})
			after := promptCountRatios(t, model)
			require.Equal(t, tc.compared, after.GetSampleCount()-before.GetSampleCount())
			want := float64(tc.compared) * float64(counted) / float64(tc.reported)
			require.InDelta(t, want, after.GetSampleSum()-before.GetSampleSum(), 1e-9)
		})
	}
}

// An answer that needed compressed context back reports the usage of both
// calls, and the count is of the first alone.
func TestPromptCountRatioLeavesOutAContextRecovery(t *testing.T) {
	const model = "prompt-count-recovery"
	followup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"second","model":"` + model + `","usage":{"prompt_tokens":1800,"completion_tokens":5,"total_tokens":1805},
			"choices":[{"index":0,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}`))
	}))
	t.Cleanup(followup.Close)
	const retrieve = `{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"vsr_context_retrieve","arguments":"{\"key\":\"key-1\"}"}}]}`
	for _, tc := range []struct {
		name, message, finish string
		prompt                int
		compared              uint64
	}{
		{"one call", `{"role":"assistant","content":"done"}`, "stop", 1200, 1},
		{"a second call with the context", retrieve, "tool_calls", 3000, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := &recoveryStoreStub{}
			router := providerCacheUsageRouter(model)
			router.Config.Looper = config.LooperConfig{Endpoint: followup.URL}
			router.CompressionRecovery = store
			decision := &config.Decision{Name: "recoverable", Plugins: []config.DecisionPlugin{{
				Type:          config.DecisionPluginContext,
				Configuration: compressPayload(map[string]interface{}{"recovery": map[string]interface{}{"enabled": true, "store": "redis"}}),
			}}}
			ctx := &RequestContext{
				RequestID: "request-1", RequestModel: model, VSRSelectedModel: model,
				VSRSelectedDecisionName: decision.Name, VSRSelectedDecision: decision,
				ContextCompressionRecoveryKeys: []string{"key-1"}, Headers: map[string]string{"x-authz-user-id": "user-1"},
				SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.OpenAIChatV1,
				SemanticRequest: testNeutralRequest(model, strings.Repeat("count these words ", 400)),
			}
			scope := router.contextCompressionScope(ctx)
			require.NoError(t, store.Put(t.Context(), contextcompression.RecoveryEntry{Key: "key-1", Scope: scope, Content: "the full context"}, time.Hour))
			router.captureRequestDemand(ctx, requestDemandStageProviderBound, ctx.SemanticRequest, model)
			before := promptCountRatios(t, model).GetSampleCount()

			first := fmt.Sprintf(`{"id":"first","object":"chat.completion","created":1,"model":%q,"usage":{"prompt_tokens":1200,"completion_tokens":3,"total_tokens":1203},
				"choices":[{"index":0,"finish_reason":%q,"message":%s}]}`, model, tc.finish, tc.message)
			response, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: []byte(first), EndOfStream: true},
			}, ctx)
			require.NoError(t, err)
			require.NotNil(t, response)

			require.EqualValues(t, tc.prompt, *ctx.SemanticResponse.Usage.InputTotal.Value)
			require.Equal(t, tc.compared, promptCountRatios(t, model).GetSampleCount()-before)
		})
	}
}

// The first model is refused before its request is encoded. The alternate is
// compared by the request that its own backend gets.
func TestPromptCountRatioOfAnAlternate(t *testing.T) {
	for mode, adapter := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			g, _ := newCompressionParityGateway(t, adapter, finalAdmissionModelPair, 1500, 0, 290, false)
			g.wide.promptTokens = 2000
			for _, tc := range []struct {
				name, tools string
				compared    uint64
			}{
				{"the prompt that was counted", "", 1},
				{"tools a Chat backend does not get", `"tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":"none",`, 0},
			} {
				t.Run(tc.name, func(t *testing.T) {
					before := promptCountRatios(t, "wide").GetSampleCount()
					body := `{"model":"auto","max_tokens":16,` + tc.tools + `"messages":[{"role":"user","content":"What are the refund terms?"}]}`
					response := g.post("/v1/chat/completions", body, "")
					require.Equal(t, http.StatusOK, response.Code, response.Body.String())
					require.Empty(t, g.small.ownCalls())
					calls := g.wide.ownCalls()
					require.Len(t, calls, 1)
					require.Empty(t, calls[0].Tools)
					require.Equal(t, tc.compared, promptCountRatios(t, "wide").GetSampleCount()-before)
				})
			}
		})
	}
}
