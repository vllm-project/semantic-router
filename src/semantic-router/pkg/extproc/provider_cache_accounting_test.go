package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func tieredProviderCacheResponses(t *testing.T) (llmprotocol.Response, llmprotocol.Response) {
	t.Helper()
	const usage = `{"input_tokens":10,"cache_read_input_tokens":10,"cache_creation_input_tokens":80,"cache_creation":{"ephemeral_5m_input_tokens":30,"ephemeral_1h_input_tokens":50},"output_tokens":2}`
	const message = `{"id":"msg_cost","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":` + usage + `}`
	engine := protocolcodec.NewBuiltinEngine()
	buffered, _, _, err := engine.DecodeResponse(llmprotocol.AnthropicMessagesV1, []byte(message))
	if err != nil {
		t.Fatal(err)
	}
	stream, _, err := engine.EncodeResponseStream(llmprotocol.AnthropicMessagesV1, buffered, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "claude"})
	if err != nil {
		t.Fatal(err)
	}
	streamed, _, err := engine.DecodeResponseStream(llmprotocol.AnthropicMessagesV1, stream, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "claude"})
	if err != nil {
		t.Fatal(err)
	}
	return buffered, streamed
}

func TestProviderCacheAccountingBufferedStreamingReplay(t *testing.T) {
	buffered, streamed := tieredProviderCacheResponses(t)
	write, write1h := 4.0, 8.0
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(1), CacheWritePer1M: &write, CacheWrite1hPer1M: &write1h, CompletionPer1M: 10}
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{"claude": {Pricing: pricing}}}}}
	var previous *store.ProviderCacheAccounting
	for i, response := range []llmprotocol.Response{buffered, streamed} {
		ctx := replayCostContext("claude", "claude")
		ctx.SemanticResponse = &response
		snapshot := router.buildReplayUsageCost(ctx, responseUsageFromSemanticUsage(response.Usage))
		accounting := snapshot.ProviderCache
		if accounting == nil || accounting.State != "complete" {
			t.Fatalf("incomplete accounting: %#v", accounting)
		}
		for _, pair := range []struct {
			got  *float64
			want float64
		}{
			{accounting.UncachedInput.Cost, .00002},
			{accounting.CacheRead.Cost, .00001},
			{accounting.CacheWrite.Cost, .00052},
			{accounting.CacheWrite5m.Cost, .00012},
			{accounting.CacheWrite1h.Cost, .0004},
			{accounting.Output.Cost, .00002},
			{accounting.NoCacheCost, .00022},
			{accounting.CacheSavings, -.00035},
			{snapshot.ActualCost, .00057},
		} {
			if pair.got == nil || math.Abs(*pair.got-pair.want) > 1e-12 {
				t.Fatalf("cost=%v, want %v", pair.got, pair.want)
			}
		}
		if snapshot.CostSavings == nil || *snapshot.CostSavings != 0 {
			t.Fatal("same-model routing savings must remain zero")
		}
		memory := store.NewMemoryStore(10, 0)
		id, err := memory.Add(context.Background(), store.Record{})
		if err != nil {
			t.Fatal(err)
		}
		if err = memory.UpdateUsageCost(context.Background(), id, snapshot); err != nil {
			t.Fatal(err)
		}
		record, _, err := memory.Get(context.Background(), id)
		if err != nil {
			t.Fatal(err)
		}
		encoded, err := json.Marshal(record)
		if err != nil {
			t.Fatal(err)
		}
		var decoded store.Record
		if err := json.Unmarshal(encoded, &decoded); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(decoded.ProviderCache, accounting) {
			t.Fatal("Replay JSON lost provider cache accounting")
		}
		if previous != nil && !reflect.DeepEqual(previous, accounting) {
			t.Fatal("streaming and buffered accounting differ")
		}
		assertProviderCacheMetrics(t, router, ctx, i == 1)
		previous = accounting
	}
}

func TestProviderCachePartialUsagePersistsWithoutInventingTotals(t *testing.T) {
	for _, streaming := range []bool{false, true} {
		memory := store.NewMemoryStore(10, 0)
		id, err := memory.Add(context.Background(), store.Record{})
		if err != nil {
			t.Fatal(err)
		}
		router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"claude": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 2, CompletionPer1M: 10}},
		}}}, ReplayRecorder: routerreplay.NewRecorder(memory)}
		ctx := &RequestContext{RequestModel: "claude", RouterReplayID: id, SemanticResponse: &llmprotocol.Response{Usage: llmprotocol.Usage{
			State: llmprotocol.UsageAvailable, OutputTotal: llmprotocol.TokenCount{Value: llmprotocol.Int64(2), Provenance: llmprotocol.UsageAuthoritative},
		}}}
		usage := router.takeNeutralResponseUsage(ctx)
		if streaming {
			router.reportSemanticStreamingUsage(ctx, 0, usage)
		} else {
			router.reportNonStreamingUsage(ctx, 0, usage)
		}
		record, _, err := memory.Get(context.Background(), id)
		if err != nil {
			t.Fatal(err)
		}
		if record.ProviderCache == nil || record.ProviderCache.State != "partial" || record.ProviderCache.Output.Cost == nil {
			t.Fatal("partial provider evidence was not persisted")
		}
		if record.ActualCost != nil || record.TotalTokens != nil || record.ProviderCache.CacheSavings != nil {
			t.Fatal("partial usage invented settled totals or savings")
		}
		if record.Currency == nil || *record.Currency != "USD" {
			t.Fatal("partial component cost lost its currency")
		}
	}
}

func TestProviderCacheAccountingEvidence(t *testing.T) {
	count := func(value int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
	}
	complete := llmprotocol.Usage{State: llmprotocol.UsageAvailable, InputTotal: count(100), InputCacheRead: count(20), InputCacheWrite: count(30), OutputTotal: count(2)}
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(1), CompletionPer1M: 10}
	for _, test := range []struct {
		name   string
		change func(*llmprotocol.Usage)
		state  string
	}{
		{"derived uncached input", func(*llmprotocol.Usage) {}, "complete"},
		{"explicit zero", func(u *llmprotocol.Usage) { u.InputCacheRead = count(0) }, "complete"},
		{"missing read", func(u *llmprotocol.Usage) { u.InputCacheRead = llmprotocol.TokenCount{} }, "partial"},
		{"missing write", func(u *llmprotocol.Usage) { u.InputCacheWrite = llmprotocol.TokenCount{} }, "partial"},
		{"estimated read", func(u *llmprotocol.Usage) { u.InputCacheRead.Provenance = llmprotocol.UsageEstimated }, "partial"},
		{"unavailable", func(u *llmprotocol.Usage) { *u = llmprotocol.Usage{State: llmprotocol.UsageUnavailable} }, "unavailable"},
		{"invalid total", func(u *llmprotocol.Usage) { u.InputCacheRead = count(101) }, "invalid"},
	} {
		t.Run(test.name, func(t *testing.T) {
			usage := complete
			test.change(&usage)
			result := buildProviderCacheAccounting(&RequestContext{SemanticResponse: &llmprotocol.Response{Usage: usage}}, &pricing)
			if result.State != test.state {
				t.Fatalf("state=%s, want %s", result.State, test.state)
			}
			if test.state != "complete" && (result.CacheSavings != nil || result.NoCacheCost != nil) {
				t.Fatal("incomplete usage produced cache savings")
			}
			if usage.InputCacheRead.Value == nil && result.CacheRead.Tokens != nil {
				t.Fatal("missing read invented zero")
			}
			if test.name == "derived uncached input" && (result.UncachedInput.Provenance != "derived" || *result.UncachedInput.Tokens != 50) {
				t.Fatal("uncached input not derived from complete evidence")
			}
		})
	}
	ctx := &RequestContext{SemanticResponse: &llmprotocol.Response{Usage: complete}}
	withoutPrices := buildProviderCacheAccounting(ctx, nil)
	if withoutPrices.CacheRead.Tokens == nil || withoutPrices.CacheRead.Cost != nil || withoutPrices.CacheSavings != nil {
		t.Fatal("missing prices invented costs or lost usage")
	}
	free := buildProviderCacheAccounting(ctx, &config.ModelPricing{Currency: "USD"})
	if free.CacheSavings == nil || *free.CacheSavings != 0 {
		t.Fatal("explicit free pricing must retain zero savings")
	}
}

func TestProviderCacheAccountingOmittedForRouterCacheHit(t *testing.T) {
	count := func(value int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"claude": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(1), CompletionPer1M: 10}},
	}}}}
	ctx := replayCostContext("claude", "claude")
	ctx.SemanticResponse = &llmprotocol.Response{Usage: llmprotocol.Usage{
		State: llmprotocol.UsageAvailable, InputTotal: count(100), InputUncached: count(50),
		InputCacheRead: count(50), InputCacheWrite: count(0), OutputTotal: count(10),
	}}
	usage := responseUsageFromSemanticUsage(ctx.SemanticResponse.Usage)
	if accounting := router.buildReplayUsageCost(ctx, usage).ProviderCache; accounting == nil || accounting.CacheSavings == nil {
		t.Fatal("the cached body's usage must be complete provider evidence")
	}
	snapshot := router.buildCacheHitReplayUsage(ctx, usage)
	if snapshot.ProviderCache != nil {
		t.Fatalf("a Router response-cache hit reported provider cache accounting: %#v", snapshot.ProviderCache)
	}
	assertApproxFloat64(t, snapshot.ActualCost, 0)
}

func assertProviderCacheMetrics(t *testing.T, router *OpenAIRouter, ctx *RequestContext, streaming bool) {
	t.Helper()
	tokens := func(tier string) float64 {
		return testutil.ToFloat64(metrics.ProviderCacheWriteTokens.WithLabelValues(ctx.RequestModel, tier))
	}
	cost := func(tier string) float64 {
		return testutil.ToFloat64(metrics.ProviderCacheWriteCost.WithLabelValues(ctx.RequestModel, tier, "USD"))
	}
	before5m, before1h := tokens("5m"), tokens("1h")
	cost5m, cost1h := cost("5m"), cost("1h")
	usage := router.takeNeutralResponseUsage(ctx)
	if streaming {
		router.reportSemanticStreamingUsage(ctx, time.Second, usage)
	} else {
		router.reportNonStreamingUsage(ctx, time.Second, usage)
	}
	require.Equal(t, 30.0, tokens("5m")-before5m)
	require.Equal(t, 50.0, tokens("1h")-before1h)
	require.InDelta(t, .00012, cost("5m")-cost5m, 1e-12)
	require.InDelta(t, .0004, cost("1h")-cost1h, 1e-12)
}

func TestProviderCacheWriteTierEvidence(t *testing.T) {
	count := 10
	cache := &store.ProviderCacheAccounting{
		State:      "complete",
		CacheWrite: store.TokenCostComponent{Tokens: &count, Provenance: "authoritative"},
	}
	usage := store.UsageCost{ProviderCache: cache}
	short := metrics.ProviderCacheWriteTokens.WithLabelValues(t.Name(), "5m")
	long := metrics.ProviderCacheWriteTokens.WithLabelValues(t.Name(), "1h")
	before5m, before1h := testutil.ToFloat64(short), testutil.ToFloat64(long)
	recordProviderCacheWriteMetrics(t.Name(), usage)
	require.Equal(t, before5m, testutil.ToFloat64(short))
	require.Equal(t, before1h, testutil.ToFloat64(long))

	cache.State = "partial"
	cache.CacheWrite5m = store.TokenCostComponent{Tokens: &count, Provenance: "derived"}
	cache.CacheWrite1h = store.TokenCostComponent{Tokens: &count, Provenance: "estimated"}
	recordProviderCacheWriteMetrics(t.Name(), usage)
	require.Equal(t, float64(count), testutil.ToFloat64(short)-before5m)
	require.Equal(t, before1h, testutil.ToFloat64(long))

	cache.State = "invalid"
	recordProviderCacheWriteMetrics(t.Name(), usage)
	require.Equal(t, float64(count), testutil.ToFloat64(short)-before5m)
}

func TestProviderCacheWritesWithoutTierCountAsUnknown(t *testing.T) {
	write, write1h := 4.0, 8.0
	pricing := config.ModelPricing{Currency: "USD", PromptPer1M: 2, CachedInputPer1M: extprocFloat64Ptr(1), CacheWritePer1M: &write, CacheWrite1hPer1M: &write1h, CompletionPer1M: 10}
	chat := func(details string) string {
		return `{"id":"chatcmpl-writes","object":"chat.completion","created":1,"model":"gpt","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":2,"total_tokens":102,"prompt_tokens_details":` + details + `}}`
	}
	anthropic := func(writes string) string {
		return `{"id":"msg_writes","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":10,"output_tokens":2,` + writes + `}}`
	}
	for name, tc := range map[string]struct {
		format llmprotocol.WireFormat
		reply  string
		tokens map[string]float64
		cost   map[string]float64
	}{
		"chat reports one count": {
			format: llmprotocol.OpenAIChatV1,
			reply:  chat(`{"cached_tokens":10,"cache_write_tokens":80}`),
			tokens: map[string]float64{"unknown": 80},
			cost:   map[string]float64{"unknown": .00032},
		},
		"chat reports zero writes": {
			format: llmprotocol.OpenAIChatV1,
			reply:  chat(`{"cached_tokens":10,"cache_write_tokens":0}`),
			tokens: map[string]float64{"unknown": 0},
			cost:   map[string]float64{"unknown": 0},
		},
		"chat reports no writes": {
			format: llmprotocol.OpenAIChatV1,
			reply:  chat(`{"cached_tokens":10}`),
			tokens: map[string]float64{},
			cost:   map[string]float64{},
		},
		"anthropic without tiers": {
			format: llmprotocol.AnthropicMessagesV1,
			reply:  anthropic(`"cache_creation_input_tokens":80`),
			tokens: map[string]float64{"unknown": 80},
			cost:   map[string]float64{"unknown": .00032},
		},
		"anthropic with one tier": {
			format: llmprotocol.AnthropicMessagesV1,
			reply:  anthropic(`"cache_creation_input_tokens":80,"cache_creation":{"ephemeral_1h_input_tokens":50}`),
			tokens: map[string]float64{"1h": 50, "unknown": 30},
			cost:   map[string]float64{"1h": .0004, "unknown": .00012},
		},
		"anthropic with both tiers": {
			format: llmprotocol.AnthropicMessagesV1,
			reply:  anthropic(`"cache_creation_input_tokens":80,"cache_creation":{"ephemeral_5m_input_tokens":30,"ephemeral_1h_input_tokens":50}`),
			tokens: map[string]float64{"5m": 30, "1h": 50},
			cost:   map[string]float64{"5m": .00012, "1h": .0004},
		},
	} {
		for _, streaming := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/streaming=%t", name, streaming), func(t *testing.T) {
				model := t.Name()
				response, _, _, err := protocolcodec.NewBuiltinEngine().DecodeResponse(tc.format, []byte(tc.reply))
				require.NoError(t, err)
				router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{model: {Pricing: pricing}}}}}
				ctx := replayCostContext(model, model)
				ctx.SemanticResponse = &response
				usage := router.takeNeutralResponseUsage(ctx)
				if streaming {
					router.reportSemanticStreamingUsage(ctx, time.Second, usage)
				} else {
					router.reportNonStreamingUsage(ctx, time.Second, usage)
				}
				require.Equal(t, tc.tokens, cacheWritesByRetention(t, "llm_provider_cache_write_tokens_total", model))
				require.InDeltaMapValues(t, tc.cost, cacheWritesByRetention(t, "llm_provider_cache_write_cost_total", model), 1e-12)
			})
		}
	}
}

// cacheWritesByRetention reads every series the counter holds for one model.
func cacheWritesByRetention(t *testing.T, name, model string) map[string]float64 {
	t.Helper()
	families, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	values := map[string]float64{}
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["model"] == model {
				values[labels["retention"]] = metric.GetCounter().GetValue()
			}
		}
	}
	return values
}

func TestProviderCacheStreamingLooperDoesNotReportSynthesisAsParent(t *testing.T) {
	_, synthesis := tieredProviderCacheResponses(t)
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(1, 0))
	id, err := recorder.AddRecord(routerreplay.RoutingRecord{RequestID: t.Name()})
	require.NoError(t, err)
	router := &OpenAIRouter{ReplayRecorder: recorder}
	ctx := &RequestContext{
		RequestModel:          t.Name(),
		RouterReplayID:        id,
		LooperStreamingActive: true,
		LooperTargetModel:     "claude",
		SemanticResponse:      &synthesis,
	}
	ctx.LooperIntermediateUsage.PromptTokens = 40
	ctx.LooperIntermediateUsage.TotalTokens = 40

	writes := func(tier string) float64 {
		return testutil.ToFloat64(metrics.ProviderCacheWriteTokens.WithLabelValues(ctx.RequestModel, tier))
	}
	before5m, before1h := writes("5m"), writes("1h")
	router.reportSemanticStreamingUsage(ctx, time.Second, router.takeNeutralResponseUsage(ctx))

	record, ok := recorder.GetRecord(id)
	require.True(t, ok)
	require.NotNil(t, record.TotalTokens)
	require.Equal(t, 142, *record.TotalTokens)
	require.NotNil(t, record.CacheWriteTokens)
	require.Equal(t, 80, *record.CacheWriteTokens)
	require.Nil(t, record.ProviderCache, "the last call only accounts for 102 of the parent's 142 tokens")
	require.Equal(t, before5m, writes("5m"))
	require.Equal(t, before1h, writes("1h"))
}
