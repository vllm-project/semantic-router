package dynamo

import (
	"math"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

const minCacheSamples = 3

func (p *pool) pressureOf(ranks observations) (runtimemetrics.Pressure, error) {
	var pressure runtimemetrics.Pressure
	// Match the shared Pressure contract: SR cannot pin the request to a
	// specific rank, so a less busy peer cannot offset a near-full rank.
	for _, r := range ranks.rows {
		if r.KVUsageRatio != nil && (pressure.KVUsage == nil || *r.KVUsageRatio > *pressure.KVUsage) {
			pressure.KVUsage = r.KVUsageRatio
		}
		if r.HeadroomTokens != nil && (pressure.HeadroomTokens == nil || *r.HeadroomTokens < *pressure.HeadroomTokens) {
			pressure.HeadroomTokens = r.HeadroomTokens
		}
	}
	queue, err := p.queueDepth()
	pressure.QueuedRequests = queue
	return pressure, err
}

// Only scheduler pending gauges measure backlog. HTTP waiters also include
// tokenization and prefill, even when no requests are queued.
func (p *pool) queueDepth() (*uint64, error) {
	if len(p.queued) == 0 {
		return nil, nil
	}
	var depth int
	for _, count := range p.queued {
		if count > math.MaxInt-depth {
			return nil, errInvalidMetrics
		}
		depth += count
	}
	// The shared queue has no rank labels. Estimate the busiest worker's
	// minimum backlog without assigning the same requests to every rank.
	if depth < 0 || p.available <= 0 {
		return nil, errInvalidMetrics
	}
	q := uint64(depth) / uint64(p.available)
	if depth%p.available != 0 {
		q++
	}
	return &q, nil
}

// Histogram totals are cumulative. Compare aligned observations from the
// same frontend incarnation and weight the interval by prompt tokens.
type cacheSample struct {
	start             float64
	count, hit, input int
}

func (p *pool) cacheSample(start float64) (cacheSample, bool) {
	count, c := p.values[hitCount]
	inputs, i := p.values[promptCount]
	hits, h := p.values[hitSum]
	tokens, t := p.values[promptSum]
	return cacheSample{start, count, hits, tokens}, start > 0 && c && i && h && t && count == inputs && hits <= tokens
}

func (s cacheSample) ratioSince(prev cacheSample) *float64 {
	hits, tokens := s.hit-prev.hit, s.input-prev.input
	if s.start != prev.start || s.count-prev.count < minCacheSamples || hits < 0 || tokens <= 0 || hits > tokens {
		return nil
	}
	ratio := float64(hits) / float64(tokens)
	return &ratio
}
