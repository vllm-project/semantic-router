package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	// ProviderCacheReadTokens counts provider prompt-cache read tokens by model.
	ProviderCacheReadTokens = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_read_tokens_total",
		Help: "Provider prompt-cache read tokens from settled usage that reports them as authoritative or derived. Router response-cache hits are not provider reads.",
	}, []string{"model"})
	// ProviderCacheResponses counts settled provider responses by the state of
	// their prompt-cache usage.
	ProviderCacheResponses = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_responses_total",
		Help: "Settled provider responses by prompt-cache usage state: complete, partial, unavailable or invalid. Reads are counted only under complete and partial.",
	}, []string{"model", "state"})
	// ProviderCacheExpectedTokens counts the prompt tokens the Router expected
	// in a model's prompt cache when a session's next turn reached it.
	ProviderCacheExpectedTokens = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_expected_tokens_total",
		Help: "Prompt tokens a session's previous answer left in the model's prompt cache, counted when the next turn reports its cache reads. Turns whose reads say nothing about the cache are left out.",
	}, []string{"model"})
	// ProviderCacheMissingTokens counts the expected tokens the turn did not
	// read from the cache.
	ProviderCacheMissingTokens = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_missing_tokens_total",
		Help: "The part of llm_provider_cache_expected_tokens_total that the next turn did not read from the model's prompt cache.",
	}, []string{"model"})
)

// RecordExpectedProviderCache counts one turn's expected cached prompt tokens
// and the part of them it did not read.
func RecordExpectedProviderCache(model string, expected, missing int) {
	model = labelOrUnknown(model)
	ProviderCacheExpectedTokens.WithLabelValues(model).Add(float64(expected))
	ProviderCacheMissingTokens.WithLabelValues(model).Add(float64(missing))
}

// RecordProviderCacheUsage counts one settled response under its usage state,
// and its read tokens when the usage reports them. A nil readTokens records
// no read series, so missing usage never reads as zero reads.
func RecordProviderCacheUsage(model, state string, readTokens *int) {
	switch state {
	case "complete", "partial":
	case "unavailable", "invalid":
		readTokens = nil
	default:
		return
	}
	model = labelOrUnknown(model)
	ProviderCacheResponses.WithLabelValues(model, state).Inc()
	if readTokens != nil && *readTokens >= 0 {
		ProviderCacheReadTokens.WithLabelValues(model).Add(float64(*readTokens))
	}
}
