package vllmrouter

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"

// minCacheSamples is the smallest rolling request window whose cached-prompt
// mean is treated as evidence rather than noise.
const minCacheSamples = 3

// pressureOf reduces one pool's scheduler diagnostics to model-level capacity
// evidence. Only ranks whose backend observation is fresh contribute, so a
// stale rank is absent rather than idle. Ranks are reduced to the worst case
// (highest KV, smallest headroom, deepest queue) and never summed. Program
// forecasts are deliberately excluded: they describe existing Programs, not
// the request being routed.
func pressureOf(s runtimemetrics.Scheduling) runtimemetrics.Pressure {
	var p runtimemetrics.Pressure
	if s.Status != "available" {
		return p
	}
	var weightedCache float64
	var cacheSamples uint64
	for _, rank := range s.Ranks {
		if rank.ObservationFresh == nil || !*rank.ObservationFresh {
			continue
		}
		if rank.KVUsageRatio != nil && (p.KVUsage == nil || *rank.KVUsageRatio > *p.KVUsage) {
			value := *rank.KVUsageRatio
			p.KVUsage = &value
		}
		if rank.HeadroomTokens != nil && (p.HeadroomTokens == nil || *rank.HeadroomTokens < *p.HeadroomTokens) {
			value := *rank.HeadroomTokens
			p.HeadroomTokens = &value
		}
		// The router queue and the backend queue are different stages of the
		// same request path, so one rank's depth is their sum.
		if rank.RouterQueuedRequests != nil || rank.BackendWaiting != nil {
			var depth uint64
			if rank.RouterQueuedRequests != nil {
				depth += *rank.RouterQueuedRequests
			}
			if rank.BackendWaiting != nil {
				depth += *rank.BackendWaiting
			}
			if p.QueuedRequests == nil || depth > *p.QueuedRequests {
				p.QueuedRequests = &depth
			}
		}
		if rank.Rolling.CachedPromptRatio != nil && rank.Rolling.Samples != nil && *rank.Rolling.Samples >= minCacheSamples {
			weightedCache += *rank.Rolling.CachedPromptRatio * float64(*rank.Rolling.Samples)
			cacheSamples += *rank.Rolling.Samples
		}
	}
	if cacheSamples > 0 {
		mean := weightedCache / float64(cacheSamples)
		p.CachedPromptRatio = &mean
	}
	return p
}
