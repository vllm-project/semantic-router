package extproc

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelpricing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	replaystore "github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// TestALooperRequestRecordsItsTemplateNodeDurations serves a Looper decision
// through the ext_proc adapter and reads the request-graph node durations its
// built-in template recorded.
func TestALooperRequestRecordsItsTemplateNodeDurations(t *testing.T) {
	var fixture looperFixture
	for _, candidate := range looperFixtures {
		if candidate.name == "escalate" {
			fixture = candidate
		}
	}
	observations := func(nodeType string) uint64 {
		histogram, ok := metrics.RequestGraphNodeDuration.WithLabelValues(nodeType, "looper.escalate").(prometheus.Metric)
		require.True(t, ok)
		var sample dto.Metric
		require.NoError(t, histogram.Write(&sample))
		return sample.GetHistogram().GetSampleCount()
	}
	algorithm, responded := observations(looper.StepType), observations(graph.TypeRespond)

	harness := newLooperHarness(t, fixture)
	record := harness.serve(t, looperAdapters["extproc"](harness.router), fixture.request)

	require.Equal(t, 200, record.Response.Status)
	assert.Equal(t, uint64(1), observations(looper.StepType)-algorithm, "the algorithm step")
	assert.Equal(t, uint64(1), observations(graph.TypeRespond)-responded, "the respond step")
}

func TestRecordSuccessfulLooperExecutionRecordsAggregateSessionUsageWithoutModelPricing(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"synthesizer": {
				Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 100, CompletionPer1M: 200},
			},
		}},
	}}
	// The production caller applies the looper's routing facts before reaching
	// this recorder, so the test establishes the same precondition rather than
	// having the recorder re-apply them.
	ctx := &RequestContext{
		RequestID:    "req-looper-session",
		SessionID:    "session-looper",
		RequestModel: "synthesizer",
	}
	decision := &config.Decision{Name: "panel"}
	response := &looper.Response{
		Model:         "synthesizer",
		AlgorithmType: config.DecisionAlgorithmFusion,
		Usage: looper.TokenUsage{
			PromptTokens:     1_000,
			CompletionTokens: 200,
			TotalTokens:      1_200,
		},
	}

	router.recordSuccessfulLooperExecution(response, "vllm-sr/auto", decision, ctx, nil)

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("session-looper", time.Now())
	require.True(t, ok)
	assert.Equal(t, "synthesizer", snapshot.CurrentModel)
	assert.Equal(t, int64(1_000), snapshot.CumulativePromptTokens)
	assert.Equal(t, int64(200), snapshot.CumulativeCompletionTokens)
	assert.Zero(t, snapshot.CumulativeCost, "aggregate Looper usage must not inherit final-model pricing")
}

func TestLooperResponseUsageMetricsPreservesCacheAndCompleteness(t *testing.T) {
	complete := looperResponseUsageMetrics(looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120,
		CachedInputTokens: 40, CacheWriteTokens: 10,
	})
	assert.False(t, complete.invalid)
	assert.Equal(t, 40, complete.cachedPromptTokens)
	assert.True(t, complete.cachedPromptTokensReported)
	assert.Equal(t, 10, complete.cacheWriteTokens)
	assert.True(t, complete.cacheWriteTokensReported)
	assert.True(t, complete.completionTokensReported)

	unreported := looperResponseUsageMetrics(looper.TokenUsage{PromptTokens: 100, Unreported: true})
	assert.True(t, unreported.invalid)
	assert.Equal(t, "looper_usage_unreported", unreported.invalidReason)
	assert.Zero(t, unreported.promptTokens)

	incomplete := looperResponseUsageMetrics(looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 999,
		CachedInputTokens: 40,
	})
	assert.True(t, incomplete.invalid)
	assert.Equal(t, "looper_usage_incomplete", incomplete.invalidReason)
	assert.Equal(t, 40, incomplete.cachedPromptTokens)

	empty := looperResponseUsageMetrics(looper.TokenUsage{})
	assert.False(t, empty.invalid)
	assert.True(t, empty.completionTokensReported)
	assert.Zero(t, empty.completionTokens)
}

func TestUsageReportsCacheReadsOnly(t *testing.T) {
	// A single response with a cache-read count and no cache-write count is
	// prefix caching (vLLM, OpenAI-style): reads only.
	assert.True(t, usageReportsCacheReadsOnly(responseUsageMetrics{cachedPromptTokensReported: true}))
	// A reported write count, even zero, is a backend that reports writes.
	assert.False(t, usageReportsCacheReadsOnly(responseUsageMetrics{
		cachedPromptTokensReported: true, cacheWriteTokensReported: true,
	}))
	assert.False(t, usageReportsCacheReadsOnly(responseUsageMetrics{}))
	// A Looper aggregate cannot tell an omitted write count from a zero one.
	assert.False(t, usageReportsCacheReadsOnly(looperResponseUsageMetrics(looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, CachedInputTokens: 40,
	})))
}

func TestRecordSuccessfulLooperExecutionRecordsCacheTokenBuckets(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{RequestID: "req-looper-cache", SessionID: "session-cache", RequestModel: "synthesizer"}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "synthesizer",
		Usage: looper.TokenUsage{
			PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120,
			CachedInputTokens: 40, CacheWriteTokens: 10,
		},
	}, "vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("session-cache", time.Now())
	require.True(t, ok)
	assert.Equal(t, int64(100), snapshot.CumulativePromptTokens)
	assert.Equal(t, int64(40), snapshot.CumulativeCachedTokens)
	assert.Equal(t, int64(10), snapshot.CumulativeCacheWriteTokens)
	assert.Equal(t, int64(20), snapshot.CumulativeCompletionTokens)
}

func TestRecordSuccessfulLooperExecutionEstimatesCacheWhenBackendOmitsIt(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{
		RequestID: "req-looper-no-cache", SessionID: "session-no-cache",
		RequestModel: "synthesizer", PreviousModel: "synthesizer",
		HistoryTokenCount: 800, CacheWarmthEstimate: 1,
	}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "synthesizer",
		Usage: looper.TokenUsage{PromptTokens: 1000, CompletionTokens: 20, TotalTokens: 1020},
	}, "vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("session-no-cache", time.Now())
	require.True(t, ok)
	assert.Equal(t, "router_estimated", snapshot.LastCacheAccountingSource)
	assert.Equal(t, int64(800), snapshot.CumulativeEstimatedCachedTokens)
}

func TestRecordSuccessfulLooperExecutionSkipsUnreportedUsageTotals(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{RequestID: "req-looper-unreported", SessionID: "session-unreported", RequestModel: "synthesizer"}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "synthesizer",
		Usage: looper.TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, Unreported: true},
	}, "vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)

	_, ok := sessiontelemetry.GetRouterSessionSnapshot("session-unreported", time.Now())
	assert.False(t, ok, "unreported looper usage must not create complete-looking session totals")
}

func TestRecordSuccessfulLooperExecutionKeepsLastModelForUnreportedUsage(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	decision := &config.Decision{Name: "panel"}
	first := &RequestContext{RequestID: "req-looper-a", SessionID: "session-switch", RequestModel: "model-a"}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "model-a",
		Usage: looper.TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120},
	}, "vllm-sr/auto", decision, first, nil)

	second := &RequestContext{RequestID: "req-looper-b", SessionID: "session-switch", RequestModel: "model-b"}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "model-b",
		Usage: looper.TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, Unreported: true},
	}, "vllm-sr/auto", decision, second, nil)

	model, ok := sessiontelemetry.GetLastModel(routingSessionStateKey(second))
	require.True(t, ok)
	assert.Equal(t, "model-b", model)
}

func TestRecordSuccessfulLooperExecutionRecordsReportedZeroOutput(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)

	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{
		RequestID: "req-looper-empty", SessionID: "session-empty", RequestModel: "synthesizer",
		VSRProgressGateConfig: &config.ProgressGateConfig{Enabled: true, WindowSize: 8, WindowTTLSeconds: 900},
	}
	router.recordSuccessfulLooperExecution(&looper.Response{
		Model: "synthesizer",
		Usage: looper.TokenUsage{},
	}, "vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)

	window := sessiontelemetry.RecentTurnOutcomes(routingLearningStateKey(ctx), time.Now())
	require.Len(t, window, 1)
	assert.Equal(t, sessiontelemetry.TurnNoProgress, window[0].Category)
}

func TestUpdateLooperReplayUsageCopiesCacheBuckets(t *testing.T) {
	recorder := routerreplay.NewRecorder(replaystore.NewMemoryStore(10, 0))
	id, err := recorder.AddRecord(routerreplay.RoutingRecord{RequestID: "replay-looper"})
	require.NoError(t, err)

	router := &OpenAIRouter{ReplayRecorder: recorder}
	ctx := &RequestContext{RouterReplayID: id, RouterReplayRecorder: recorder}
	router.updateLooperReplayUsage(ctx, looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120,
		CachedInputTokens: 40, CacheWriteTokens: 10,
	}, 1)

	record, ok := recorder.GetRecord(id)
	require.True(t, ok)
	require.NotNil(t, record.CachedPromptTokens)
	require.NotNil(t, record.CacheWriteTokens)
	assert.Equal(t, 40, *record.CachedPromptTokens)
	assert.Equal(t, 10, *record.CacheWriteTokens)
	assert.Equal(t, 120, *record.TotalTokens)
}

func TestUpdateLooperReplayUsageSkipsUnreportedAggregates(t *testing.T) {
	recorder := routerreplay.NewRecorder(replaystore.NewMemoryStore(10, 0))
	id, err := recorder.AddRecord(routerreplay.RoutingRecord{RequestID: "replay-unreported"})
	require.NoError(t, err)

	router := &OpenAIRouter{ReplayRecorder: recorder}
	ctx := &RequestContext{RouterReplayID: id, RouterReplayRecorder: recorder}
	router.updateLooperReplayUsage(ctx, looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, Unreported: true,
	}, 1)

	record, ok := recorder.GetRecord(id)
	require.True(t, ok)
	assert.Nil(t, record.TotalTokens)
	assert.Nil(t, record.CachedPromptTokens)
}

func TestUpdateLooperReplayUsageSkipsIncompleteAggregates(t *testing.T) {
	recorder := routerreplay.NewRecorder(replaystore.NewMemoryStore(10, 0))
	id, err := recorder.AddRecord(routerreplay.RoutingRecord{RequestID: "replay-incomplete"})
	require.NoError(t, err)

	router := &OpenAIRouter{ReplayRecorder: recorder}
	ctx := &RequestContext{RouterReplayID: id, RouterReplayRecorder: recorder}
	router.updateLooperReplayUsage(ctx, looper.TokenUsage{
		PromptTokens: 100, CompletionTokens: 20, TotalTokens: 999,
	}, 1)

	record, ok := recorder.GetRecord(id)
	require.True(t, ok)
	assert.Nil(t, record.PromptTokens)
	assert.Nil(t, record.CompletionTokens)
	assert.Nil(t, record.TotalTokens)
	assert.Nil(t, record.CachedPromptTokens)
	assert.Nil(t, record.CacheWriteTokens)
}

func TestLooperStreamingSumIsNotReadsOnlyButItsLastCallIs(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	authoritative := func(v int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: replayInt64Ptr(v), Provenance: llmprotocol.UsageAuthoritative}
	}
	// The intermediate calls' 19000 prompt tokens are added to the final
	// response, which reports a cache read and no write count.
	reqCtx := &RequestContext{
		RequestID: "req-looper-stream-cache", SessionID: "session-looper-stream-cache", RequestModel: "synthesizer",
		LooperStreamingActive: true,
		LooperIntermediateUsage: looper.TokenUsage{
			PromptTokens: 19000, CompletionTokens: 300, TotalTokens: 19300,
		},
		SemanticResponse: &llmprotocol.Response{
			Usage: llmprotocol.Usage{
				State:          llmprotocol.UsageAvailable,
				InputTotal:     authoritative(1000),
				InputCacheRead: authoritative(500),
				OutputTotal:    authoritative(500),
				Total:          authoritative(1500),
			},
		},
	}

	usage := (&OpenAIRouter{}).takeNeutralResponseUsage(reqCtx)
	require.False(t, usage.invalid)
	require.Equal(t, 20000, usage.promptTokens)
	// The counts span several calls, so the missing write count says nothing
	// about the backend: the aggregate is not reads-only.
	assert.True(t, usage.cacheCountsAggregated)
	assert.False(t, usageReportsCacheReadsOnly(usage))

	recordRouterSessionUsageFromContext(reqCtx, usage, sessiontelemetry.TurnPricing{}, routerCacheAccounting{})
	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot(routingSessionStateKey(reqCtx), time.Now())
	require.True(t, ok)
	require.NotNil(t, snapshot.LastCacheReceipt)
	// The receipt holds the final call alone, which did report reads only.
	assert.True(t, snapshot.LastCacheReceipt.CacheReadsOnly)
	assert.Equal(t, 1000, snapshot.LastCacheReceipt.Usage.PromptTokens)
	assert.Equal(t, 500, snapshot.LastCacheReceipt.Usage.CachedInputTokens)
}

// The session's receipt prices a switch away from the model that answered, so
// calls the Looper made before it must not change the decision.
func TestLooperReceiptHoldsOnlyTheLastCall(t *testing.T) {
	const prompt, read, written, output = 20000, 18000, 1000, 500
	usageBody := func(details string) looper.TokenUsage {
		var usage looper.TokenUsage
		require.NoError(t, json.Unmarshal([]byte(`{"prompt_tokens":20000,"completion_tokens":500,"total_tokens":20500`+details+`}`), &usage))
		return usage
	}
	reported := usageBody(`,"prompt_tokens_details":{"cached_tokens":18000,"cache_write_tokens":1000}`)
	readsOnly := usageBody(`,"prompt_tokens_details":{"cached_tokens":18000}`)
	silentPanel := looper.TokenUsage{PromptTokens: 3 * prompt, CompletionTokens: 3 * output, TotalTokens: 3 * (prompt + output)}
	cachedPanel := silentPanel
	cachedPanel.CachedInputTokens, cachedPanel.CacheWriteTokens = 3*read, 3*written

	for _, tt := range []struct {
		name               string
		panel, last        looper.TokenUsage
		reported, readOnly bool
		prefix             int
		decision           string
	}{
		{"panel without cache counts", silentPanel, reported, true, false, 19000, selection.CacheEconomicsHold},
		{"panel with cache counts", cachedPanel, reported, true, false, 19000, selection.CacheEconomicsHold},
		{"last call reports reads only", cachedPanel, readsOnly, true, true, 20000, selection.CacheEconomicsHold},
		{"last call reports no cache counts", cachedPanel, usageBody(``), false, false, 0, selection.CacheEconomicsFallback},
	} {
		for _, streamed := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, streamed %v", tt.name, streamed), func(t *testing.T) {
				sessiontelemetry.ResetForTesting()
				sessiontelemetry.ResetLastModelForTesting()
				t.Cleanup(sessiontelemetry.ResetForTesting)
				t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

				ctx := &RequestContext{RequestID: "req-last-call", SessionID: "session-last-call", RequestModel: "current"}
				sum := tt.panel.Add(&looper.ModelResponse{Usage: tt.last})
				router := &OpenAIRouter{Config: &config.RouterConfig{}}
				if streamed {
					ctx.LooperStreamingActive, ctx.LooperIntermediateUsage = true, tt.panel
					ctx.SemanticResponse = &llmprotocol.Response{Usage: semanticUsageOfCall(tt.last)}
					recordSessionTurn(ctx, router.takeNeutralResponseUsage(ctx), sessiontelemetry.TurnPricing{})
				} else {
					router.recordSuccessfulLooperExecution(&looper.Response{Model: "current", Usage: sum, FinalCallUsage: tt.last},
						"vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)
				}

				snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot(routingSessionStateKey(ctx), time.Now())
				require.True(t, ok)
				assert.Equal(t, sum.PromptTokens, snapshot.CumulativePromptTokens, "the totals keep the sum")
				assert.Equal(t, sum.CachedInputTokens, snapshot.CumulativeCachedTokens)
				assert.Equal(t, sum.CompletionTokens, snapshot.CumulativeCompletionTokens)

				receipt := snapshot.LastCacheReceipt
				require.NotNil(t, receipt)
				assert.Equal(t, prompt, receipt.Usage.PromptTokens)
				assert.Equal(t, tt.reported, receipt.CacheReported)
				assert.Equal(t, tt.readOnly, receipt.CacheReadsOnly)

				got := selection.EvaluateCacheSwitch(lastCallSwitch(receipt))
				assert.Equal(t, tt.decision, got.Decision, got.Reason)
				assert.Equal(t, tt.prefix, got.CachedPrefixTokens)
			})
		}
	}
}

func TestLooperReceiptHasNoCacheCountsWhenTheLastCallIsUnknown(t *testing.T) {
	sessiontelemetry.ResetForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetForTesting)
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	ctx := &RequestContext{RequestID: "req-unknown-call", SessionID: "session-unknown-call", RequestModel: "current"}
	(&OpenAIRouter{Config: &config.RouterConfig{}}).recordSuccessfulLooperExecution(&looper.Response{
		Model: "current",
		Usage: looper.TokenUsage{PromptTokens: 100, CompletionTokens: 20, TotalTokens: 120, CachedInputTokens: 40, CacheWriteTokens: 10},
	}, "vllm-sr/auto", &config.Decision{Name: "panel"}, ctx, nil)

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot(routingSessionStateKey(ctx), time.Now())
	require.True(t, ok)
	require.NotNil(t, snapshot.LastCacheReceipt)
	assert.Equal(t, int64(40), snapshot.CumulativeCachedTokens)
	assert.Equal(t, selection.CacheReasonCacheNotReported, selection.EvaluateCacheSwitch(lastCallSwitch(snapshot.LastCacheReceipt)).Reason)
}

// lastCallSwitch asks for a switch to a model at 90% of the current one's prices.
func lastCallSwitch(receipt *modelpricing.Receipt) selection.CacheSwitchInput {
	rates := func(share float64) modelpricing.Rates {
		read, write := 0.30*share, 3.75*share
		return modelpricing.Rates{Currency: "USD", PromptPer1M: 3 * share, CachedInputPer1M: &read, CacheWritePer1M: &write, CompletionPer1M: 15 * share}
	}
	return selection.CacheSwitchInput{
		Config:  config.CacheEconomicsConfig{CacheTTLSeconds: 300, DefaultRemainingTurns: 3},
		Current: "current", Proposed: "proposed", Receipt: receipt, ReceiptAge: time.Minute,
		Rates: map[string]modelpricing.Rates{"current": rates(1), "proposed": rates(0.9)},
	}
}

func semanticUsageOfCall(usage looper.TokenUsage) llmprotocol.Usage {
	count := func(v int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: replayInt64Ptr(v), Provenance: llmprotocol.UsageAuthoritative}
	}
	out := llmprotocol.Usage{
		State: llmprotocol.UsageAvailable, InputTotal: count(usage.PromptTokens),
		OutputTotal: count(usage.CompletionTokens), Total: count(usage.TotalTokens),
	}
	if usage.CacheReadReported() {
		out.InputCacheRead = count(usage.CachedInputTokens)
	}
	if usage.CacheWriteReported() {
		out.InputCacheWrite = count(usage.CacheWriteTokens)
	}
	return out
}
