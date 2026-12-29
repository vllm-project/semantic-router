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
// from the same model left in its cache, as EvaluateCacheSwitch takes it to be
// warm, and the part of it this turn did not read. The previous answer is the
// one the request was routed by, so the turn's usage must not have replaced it
// in session memory yet. A turn whose reads cannot tell is left out: a side
// call, a Looper's summed usage, and a prompt that did not grow, since an edited
// or compacted one no longer starts with the prefix.
func (r *OpenAIRouter) recordExpectedProviderCache(ctx *RequestContext, usage responseUsageMetrics) {
	if r.Config == nil || !usage.cachedPromptTokensReported || ctx.LooperStreamingActive || ctx.protectionKeyApart {
		return
	}
	now := time.Now()
	snapshot, _ := ctx.sessions.Snapshot(routingSessionStateKey(ctx), now)
	receipt := snapshot.LastCacheReceipt
	if receipt == nil || receipt.Model != ctx.RequestModel || !receipt.CacheReported ||
		usage.promptTokens <= receipt.Usage.PromptTokens {
		return
	}
	economics := r.Config.RouterLearning.Protection.Tuning.CacheEconomics.EffectiveConfig()
	if expected := selection.WarmPrefixTokens(receipt, cacheReceiptAge(receipt, now), economics); expected > 0 {
		metrics.RecordExpectedProviderCache(ctx.RequestModel, expected, max(expected-usage.cachedPromptTokens, 0))
	}
}
