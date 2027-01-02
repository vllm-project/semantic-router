package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var requestDemandTokens = promauto.NewHistogramVec(
	prometheus.HistogramOpts{
		Name:    "llm_request_demand_tokens",
		Help:    "Observed request token demand by lifecycle stage, accounting source, and component.",
		Buckets: prometheus.ExponentialBuckets(128, 2, 14),
	},
	[]string{"stage", "counting_source", "component"},
)

// RecordRequestDemand records bounded, content-free request-demand evidence.
// Stage, source, and component are closed vocabularies owned by the caller.
func RecordRequestDemand(stage, countingSource string, prompt, reservedOutput, total int, totalKnown bool) {
	stage = labelOrUnknown(stage)
	countingSource = labelOrUnknown(countingSource)
	requestDemandTokens.WithLabelValues(stage, countingSource, "prompt").Observe(float64(prompt))
	requestDemandTokens.WithLabelValues(stage, countingSource, "reserved_output").Observe(float64(reservedOutput))
	if totalKnown {
		requestDemandTokens.WithLabelValues(stage, countingSource, "total").Observe(float64(total))
	}
}

// PromptCountRatio is how far the Router's prompt counts are from the counts
// providers bill. Its buckets have edges at the default context window bands,
// 3% and 30% on either side of an exact count.
var PromptCountRatio = promauto.NewHistogramVec(
	prometheus.HistogramOpts{
		Name:    "llm_request_demand_prompt_ratio",
		Help:    "Router's prompt count of a provider-bound request over the prompt tokens its provider reported for it, by model and counting source (exact, proxy or fallback). Prompts under 1,000 reported tokens are left out.",
		Buckets: []float64{0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99, 1.01, 1.03, 1.05, 1.1, 1.2, 1.3, 1.5, 2},
	},
	[]string{"model", "counting_source"},
)

// RecordPromptCountRatio observes one request's counted prompt tokens over
// the reported ones, which must be positive.
func RecordPromptCountRatio(model, countingSource string, counted, reported int) {
	PromptCountRatio.WithLabelValues(labelOrUnknown(model), labelOrUnknown(countingSource)).Observe(float64(counted) / float64(reported))
}
