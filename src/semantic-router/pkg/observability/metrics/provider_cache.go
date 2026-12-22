package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var (
	ProviderCacheWriteTokens = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_write_tokens_total",
		Help: "Provider prompt-cache write tokens with a known retention tier.",
	}, []string{"model", "retention"})
	ProviderCacheWriteCost = promauto.NewCounterVec(prometheus.CounterOpts{
		Name: "llm_provider_cache_write_cost_total",
		Help: "Configured price times provider prompt-cache write tokens by retention tier and currency.",
	}, []string{"model", "retention", "currency"})
)

// RecordProviderCacheWrite counts each known tier once, even without pricing.
// A missing cost must not create a zero-cost series.
func RecordProviderCacheWrite(model, retention string, tokens int, currency string, cost *float64) {
	if (retention != "5m" && retention != "1h") || tokens < 0 {
		return
	}
	ProviderCacheWriteTokens.WithLabelValues(labelOrUnknown(model), retention).Add(float64(tokens))
	if cost != nil && *cost >= 0 && currency != "" {
		ProviderCacheWriteCost.WithLabelValues(labelOrUnknown(model), retention, currency).Add(*cost)
	}
}
