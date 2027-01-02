package extproc

import (
	"context"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// providerCacheUsageResponses decodes one provider reply, once buffered and
// once through its encoded stream.
func providerCacheUsageResponses(t *testing.T, format llmprotocol.WireFormat, reply string) (llmprotocol.Response, llmprotocol.Response) {
	t.Helper()
	engine := protocolcodec.NewBuiltinEngine()
	buffered, _, _, err := engine.DecodeResponse(format, []byte(reply))
	require.NoError(t, err)
	includeUsage := true // a Chat stream carries usage only when the client asks for it
	streamCtx := llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: buffered.Model,
		Options: llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
	}
	stream, _, err := engine.EncodeResponseStream(format, buffered, streamCtx)
	require.NoError(t, err)
	streamed, _, err := engine.DecodeResponseStream(format, stream, streamCtx)
	require.NoError(t, err)
	return buffered, streamed
}

// anthropicUsageReply is an Anthropic message carrying the given usage.
func anthropicUsageReply(usage string) string {
	return `{"id":"msg_usage","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":` + usage + `}`
}

// openAIChatUsageReply is an OpenAI Chat completion carrying the given usage.
func openAIChatUsageReply(usage string) string {
	return `{"id":"chatcmpl-usage","object":"chat.completion","created":1,"model":"gpt","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":` + usage + `}`
}

func providerCacheUsageRouter(model string) *OpenAIRouter {
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(1), CompletionPer1M: 10}
	return &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{model: {Pricing: pricing}},
	}}}
}

func TestProviderCacheUsageMetricsCountEachSettledResponseOnce(t *testing.T) {
	const model = "provider-cache-usage-settled"
	router := providerCacheUsageRouter(model)
	reads := func() float64 { return testutil.ToFloat64(metrics.ProviderCacheReadTokens.WithLabelValues(model)) }
	responses := func(state string) float64 {
		return testutil.ToFloat64(metrics.ProviderCacheResponses.WithLabelValues(model, state))
	}
	for _, tc := range []struct {
		name   string
		format llmprotocol.WireFormat
		reply  string
		reads  float64
		state  string
	}{
		{"cache hit", llmprotocol.AnthropicMessagesV1, anthropicUsageReply(`{"input_tokens":10,"cache_read_input_tokens":90,"cache_creation_input_tokens":0,"output_tokens":2}`), 90, "complete"},
		{"no cache", llmprotocol.AnthropicMessagesV1, anthropicUsageReply(`{"input_tokens":100,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":2}`), 0, "complete"},
		// OpenAI Chat reports cache reads but not cache writes, so the usage
		// settles as partial and its reads still count.
		{"openai cached_tokens", llmprotocol.OpenAIChatV1, openAIChatUsageReply(`{"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"prompt_tokens_details":{"cached_tokens":80}}`), 80, "partial"},
	} {
		buffered, streamed := providerCacheUsageResponses(t, tc.format, tc.reply)
		for i, response := range []llmprotocol.Response{buffered, streamed} {
			ctx := replayCostContext(model, model)
			ctx.SemanticResponse = &response
			readsBefore, stateBefore := reads(), responses(tc.state)
			usage := router.takeNeutralResponseUsage(ctx)
			if i == 0 {
				router.reportNonStreamingUsage(ctx, time.Second, usage)
			} else {
				router.reportSemanticStreamingUsage(ctx, time.Second, usage)
			}
			require.Equal(t, tc.reads, reads()-readsBefore, "%s, streaming=%t", tc.name, i == 1)
			require.Equal(t, 1.0, responses(tc.state)-stateBefore, "%s, streaming=%t", tc.name, i == 1)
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

	buffered, _ := providerCacheUsageResponses(t, llmprotocol.AnthropicMessagesV1, anthropicUsageReply(`{"input_tokens":10,"cache_read_input_tokens":90,"output_tokens":2}`))
	ctx = replayCostContext(model, model)
	ctx.SemanticResponse = &buffered
	ctx.LooperStreamingActive = true
	recordProviderCacheUsageMetrics(ctx, router.buildReplayUsageCost(ctx, router.takeNeutralResponseUsage(ctx)))
	require.False(t, metrics.ProviderCacheReadTokens.DeleteLabelValues(model), "a streaming Looper's synthesis call was counted")
}

// The session's previous answer left 1000 tokens in the cache a minute ago, and
// the next turn, of 1500, which came in 20 seconds ago, reads all or part of them.
func TestExpectedProviderCacheCountsWhatTheNextTurnNoLongerReads(t *testing.T) {
	const model = "provider-cache-expected"
	router := providerCacheUsageRouter(model)
	for _, tc := range []struct {
		name              string
		previous          func(*sessiontelemetry.SessionUsageParams)
		turn              func(*RequestContext, *responseUsageMetrics)
		expected, missing float64
	}{
		{name: "a warm prefix", expected: 1000},
		{name: "an evicted prefix", expected: 1000, missing: 800, turn: func(_ *RequestContext, usage *responseUsageMetrics) {
			usage.cachedPromptTokens = 200
		}},
		{name: "a backend that reports reads only leaves its whole prompt", expected: 1000, previous: func(p *sessiontelemetry.SessionUsageParams) {
			p.CacheWriteTokens, p.CacheReadsOnly = 0, true
		}},
		{name: "an hour-long write", expected: 1000, previous: func(p *sessiontelemetry.SessionUsageParams) {
			p.CacheWrite1hTokens, p.Timestamp = 400, p.Timestamp.Add(-10*time.Minute)
		}},
		{name: "an expired TTL", previous: func(p *sessiontelemetry.SessionUsageParams) { p.Timestamp = p.Timestamp.Add(-10 * time.Minute) }},
		{name: "another model", previous: func(p *sessiontelemetry.SessionUsageParams) { p.Model = "other" }},
		{name: "a previous answer without cache counts", previous: func(p *sessiontelemetry.SessionUsageParams) { p.CacheReported = false }},
		{name: "a compacted prompt", turn: func(_ *RequestContext, usage *responseUsageMetrics) { usage.promptTokens = 900 }},
		{name: "a turn without a read count", turn: func(_ *RequestContext, usage *responseUsageMetrics) {
			usage.cachedPromptTokens, usage.cachedPromptTokensReported = 0, false
		}},
		{name: "a turn that ends after the TTL", expected: 1000, previous: func(p *sessiontelemetry.SessionUsageParams) {
			p.Timestamp = p.Timestamp.Add(-250 * time.Second)
		}},
		{name: "a session that got another answer meanwhile", previous: func(p *sessiontelemetry.SessionUsageParams) { p.Timestamp = time.Now() }},
		{name: "a side call without protection", turn: func(ctx *RequestContext, _ *responseUsageMetrics) {
			ctx.Headers = map[string]string{headers.XClaudeCodeRequestClass: "compaction"}
		}},
		{name: "a streaming Looper", turn: func(ctx *RequestContext, _ *responseUsageMetrics) { ctx.LooperStreamingActive = true }},
	} {
		for path, report := range map[string]func(*RequestContext, time.Duration, responseUsageMetrics){
			"buffered": router.reportNonStreamingUsage, "streamed": router.reportSemanticStreamingUsage,
		} {
			t.Run(tc.name+"/"+path, func(t *testing.T) {
				sessiontelemetry.ResetRouterSessionMemoryForTesting()
				t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
				metrics.ProviderCacheExpectedTokens.DeleteLabelValues(model)
				metrics.ProviderCacheMissingTokens.DeleteLabelValues(model)
				ctx := &RequestContext{SessionID: t.Name(), RequestModel: model, StartTime: time.Now().Add(-20 * time.Second)}
				previous := sessiontelemetry.SessionUsageParams{
					SessionID: routingSessionStateKey(ctx), Model: model, PromptTokens: 1000, CachedPromptTokens: 600,
					CacheWriteTokens: 400, CacheReported: true, Timestamp: time.Now().Add(-time.Minute),
				}
				usage := responseUsageMetrics{
					promptTokens: 1500, promptTokensReported: true, cachedPromptTokens: 1000, cachedPromptTokensReported: true,
					completionTokens: 10, completionTokensReported: true,
				}
				if tc.previous != nil {
					tc.previous(&previous)
				}
				if tc.turn != nil {
					tc.turn(ctx, &usage)
				}
				sessiontelemetry.RecordSessionUsage(previous)
				report(ctx, time.Second, usage)
				require.Equal(t, tc.expected, testutil.ToFloat64(metrics.ProviderCacheExpectedTokens.WithLabelValues(model)))
				require.Equal(t, tc.missing, testutil.ToFloat64(metrics.ProviderCacheMissingTokens.WithLabelValues(model)))
			})
		}
	}
}
