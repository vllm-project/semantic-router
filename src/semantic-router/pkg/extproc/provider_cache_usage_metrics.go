package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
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
