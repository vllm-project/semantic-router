package extproc

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// The ratio compares a request's count with the usage reported for that same
// request, so usage that covers another prompt is left out.
func TestPromptCountRatioComparesARequestWithItsOwnUsage(t *testing.T) {
	const model = "prompt-count-ratio"
	router := providerCacheUsageRouter(model)
	ratios := func() *dto.Histogram {
		var metric dto.Metric
		observer := metrics.PromptCountRatio.WithLabelValues(model, string(contextCountProxy))
		require.NoError(t, observer.(prometheus.Metric).Write(&metric))
		return metric.GetHistogram()
	}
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
		{"a structured output pass", buffered, 1000, func(ctx *RequestContext) { ctx.structuredOutputPass = &structuredOutputPass{answered: true} }, 0},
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
			before := ratios()
			tc.report(ctx, time.Second, responseUsageMetrics{
				promptTokens: tc.reported, promptTokensReported: true, completionTokens: 5, completionTokensReported: true,
			})
			after := ratios()
			require.Equal(t, tc.compared, after.GetSampleCount()-before.GetSampleCount())
			want := float64(tc.compared) * float64(counted) / float64(tc.reported)
			require.InDelta(t, want, after.GetSampleSum()-before.GetSampleSum(), 1e-9)
		})
	}
}
