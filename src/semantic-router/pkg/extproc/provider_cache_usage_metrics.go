package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// recordProviderCacheUsageMetrics exports the provider prompt-cache usage that
// Replay records for the request. A streaming Looper's semantic response covers
// only its synthesis call, so it records nothing, as for its token metrics.
func recordProviderCacheUsageMetrics(ctx *RequestContext, usage store.UsageCost) {
	cache := usage.ProviderCache
	if ctx == nil || cache == nil || ctx.LooperStreamingActive {
		return
	}
	var reads *int
	if priceableProviderComponent(cache.CacheRead) {
		reads = cache.CacheRead.Tokens
	}
	metrics.RecordProviderCacheUsage(ctx.RequestModel, cache.State, reads)
}

// recordExpectedProviderCache counts the prefix the session's previous answer
// from the same model left in its cache, as EvaluateCacheSwitch took it to be
// warm when the request came in, and the part of it this turn did not read. The
// turn's usage must not have replaced the previous answer's in session memory
// yet. A turn whose reads cannot tell is left out: a side call, a Looper's
// summed usage, a prompt that did not grow, since an edited or compacted one no
// longer starts with the prefix, and a turn during which the session got another
// answer, since the receipt it was routed by is gone.
func (r *OpenAIRouter) recordExpectedProviderCache(ctx *RequestContext, usage responseUsageMetrics) {
	if r.Config == nil || !usage.cachedPromptTokensReported || ctx.LooperStreamingActive || protectionSideRequestClass(ctx) != "" {
		return
	}
	snapshot, _ := ctx.sessions.Snapshot(routingSessionStateKey(ctx), time.Now())
	receipt := snapshot.LastCacheReceipt
	if receipt == nil || receipt.Model != ctx.RequestModel || !receipt.CacheReported ||
		receipt.At.After(ctx.StartTime) || usage.promptTokens <= receipt.Usage.PromptTokens {
		return
	}
	economics := r.Config.RouterLearning.Protection.Tuning.CacheEconomics.EffectiveConfig()
	if expected := selection.WarmPrefixTokens(receipt, ctx.StartTime.Sub(receipt.At), economics); expected > 0 {
		metrics.RecordExpectedProviderCache(ctx.RequestModel, expected, max(expected-usage.cachedPromptTokens, 0))
	}
}
