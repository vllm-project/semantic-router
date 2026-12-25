package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

// How a read the Router made to keep a prompt cached went: the provider still
// held the prompt, had dropped it and wrote it again, or did not answer.
const (
	PromptCacheKeptWarm       = "kept"
	PromptCacheRewritten      = "rewritten"
	PromptCacheWarmReadFailed = "failed"
)

// PromptCacheWarmReads counts the reads that keep prompts cached while clients
// run tools (providers.models[].prompt_cache.keep_warm).
var PromptCacheWarmReads = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "llm_prompt_cache_warm_reads_total",
	Help: "Prompts the Router read again to keep them in the provider's cache while a client ran tools, by result: kept, rewritten or failed.",
}, []string{"model", "result"})

// RecordPromptCacheWarmRead counts one read by its result.
func RecordPromptCacheWarmRead(model, result string) {
	PromptCacheWarmReads.WithLabelValues(labelOrUnknown(model), result).Inc()
}
