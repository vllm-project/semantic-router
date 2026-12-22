package extproc

import (
	"context"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// providerCacheUsageResponses decodes one Anthropic message carrying usage,
// once buffered and once through its encoded stream.
func providerCacheUsageResponses(t *testing.T, usage string) (llmprotocol.Response, llmprotocol.Response) {
	t.Helper()
	message := `{"id":"msg_usage","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":` + usage + `}`
	engine := protocolcodec.NewBuiltinEngine()
	buffered, _, _, err := engine.DecodeResponse(llmprotocol.AnthropicMessagesV1, []byte(message))
	require.NoError(t, err)
	streamCtx := llmprotocol.StreamContext{Context: context.Background(), PublicModel: "claude"}
	stream, _, err := engine.EncodeResponseStream(llmprotocol.AnthropicMessagesV1, buffered, streamCtx)
	require.NoError(t, err)
	streamed, _, err := engine.DecodeResponseStream(llmprotocol.AnthropicMessagesV1, stream, streamCtx)
	require.NoError(t, err)
	return buffered, streamed
}

func providerCacheUsageRouter(model string) *OpenAIRouter {
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: 1, CompletionPer1M: 10}
	return &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{model: {Pricing: pricing}},
	}}}
}

func TestProviderCacheUsageMetricsCountEachSettledResponseOnce(t *testing.T) {
	const model = "provider-cache-usage-settled"
	router := providerCacheUsageRouter(model)
	reads := func() float64 { return testutil.ToFloat64(metrics.ProviderCacheReadTokens.WithLabelValues(model)) }
	complete := func() float64 {
		return testutil.ToFloat64(metrics.ProviderCacheResponses.WithLabelValues(model, "complete"))
	}
	for _, tc := range []struct {
		name  string
		usage string
		reads float64
	}{
		{"cache hit", `{"input_tokens":10,"cache_read_input_tokens":90,"cache_creation_input_tokens":0,"output_tokens":2}`, 90},
		{"no cache", `{"input_tokens":100,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2}`, 0},
	} {
		buffered, streamed := providerCacheUsageResponses(t, tc.usage)
		for i, response := range []llmprotocol.Response{buffered, streamed} {
			ctx := replayCostContext(model, model)
			ctx.SemanticResponse = &response
			readsBefore, completeBefore := reads(), complete()
			usage := router.takeNeutralResponseUsage(ctx)
			if i == 0 {
				router.reportNonStreamingUsage(ctx, time.Second, usage)
			} else {
				router.reportSemanticStreamingUsage(ctx, time.Second, usage)
			}
			require.Equal(t, tc.reads, reads()-readsBefore, "%s, streaming=%t", tc.name, i == 1)
			require.Equal(t, 1.0, complete()-completeBefore, "%s, streaming=%t", tc.name, i == 1)
		}
	}
}

func TestProviderCacheUsageMetricsKeepMissingUsageApartFromZero(t *testing.T) {
	const model = "provider-cache-usage-missing"
	router := providerCacheUsageRouter(model)
	t.Cleanup(func() { metrics.ProviderCacheResponses.DeleteLabelValues(model, "unavailable") })
	ctx := replayCostContext(model, model)
	ctx.SemanticResponse = &llmprotocol.Response{Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable}}
	recordProviderCacheUsageMetrics(ctx, router.buildReplayUsageCost(ctx, router.takeNeutralResponseUsage(ctx)))
	require.Equal(t, 1.0, testutil.ToFloat64(metrics.ProviderCacheResponses.WithLabelValues(model, "unavailable")))
	require.False(t, metrics.ProviderCacheReadTokens.DeleteLabelValues(model), "unavailable usage created a read series")

	buffered, _ := providerCacheUsageResponses(t, `{"input_tokens":10,"cache_read_input_tokens":90,"output_tokens":2}`)
	ctx = replayCostContext(model, model)
	ctx.SemanticResponse = &buffered
	ctx.LooperStreamingActive = true
	recordProviderCacheUsageMetrics(ctx, router.buildReplayUsageCost(ctx, router.takeNeutralResponseUsage(ctx)))
	require.False(t, metrics.ProviderCacheReadTokens.DeleteLabelValues(model), "a streaming Looper's synthesis call was counted")
}
