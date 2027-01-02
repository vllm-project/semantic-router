//go:build windows

package cache

import (
	"context"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
)

// InMemoryCache provides high-performance in-memory semantic caching
type InMemoryCache struct {
	enabled bool
}

// InMemoryCacheOptions contains configuration for the in-memory cache
type InMemoryCacheOptions struct {
	EmbeddingProvider   embedding.Provider
	Enabled             bool
	SimilarityThreshold float32
	MaxEntries          int
	TTLSeconds          int
	EvictionPolicy      EvictionPolicyType
	ShadowCache         *ShadowCacheOptions
	UseHNSW             bool
	HNSWM               int
	HNSWEfConstruction  int
	EmbeddingDeployment string
	EmbeddingDimension  int
	EmbeddingLayer      int
}

// NewInMemoryCache creates a new in-memory cache instance
func NewInMemoryCache(options InMemoryCacheOptions) *InMemoryCache {
	return &InMemoryCache{
		enabled: options.Enabled,
	}
}

// IsEnabled returns whether the cache is active
func (c *InMemoryCache) IsEnabled() bool {
	return c.enabled
}

// AddPendingRequest stores a request awaiting its response
func (c *InMemoryCache) AddPendingRequest(
	requestID string,
	model string,
	query string,
	requestBody []byte,
	ttlSeconds int,
) error {
	return nil
}

// UpdateWithResponse completes a pending request with its response
func (c *InMemoryCache) UpdateWithResponse(
	requestID string,
	responseBody []byte,
	ttlSeconds int,
) error {
	return nil
}

// AddEntry stores a complete request-response pair
func (c *InMemoryCache) AddEntry(
	_ context.Context,
	requestID string,
	model string,
	query string,
	requestBody []byte,
	responseBody []byte,
	ttlSeconds int,
) error {
	return nil
}

// FindSimilar searches for semantically similar cached requests
func (c *InMemoryCache) FindSimilar(model string, query string) ([]byte, bool, error) {
	return nil, false, nil
}

// FindSimilarWithThreshold searches for semantically similar cached requests using a specific threshold
func (c *InMemoryCache) FindSimilarWithThreshold(model string, query string, threshold float32) ([]byte, bool, error) {
	return nil, false, nil
}

// LookupSimilarWithThreshold returns a request-scoped miss in stub builds.
func (c *InMemoryCache) LookupSimilarWithThreshold(_ context.Context, model string, query string, threshold float32) (LookupResult, error) {
	return LookupResult{}, nil
}

// LookupSimilar returns a request-scoped miss in stub builds.
func (c *InMemoryCache) LookupSimilar(_ context.Context, model string, query string, bounds SimilarityBounds) (SimilarEntries, error) {
	return SimilarEntries{}, nil
}

// Close releases all resources
func (c *InMemoryCache) Close() error {
	return nil
}

// GetStats returns cache statistics
func (c *InMemoryCache) GetStats() CacheStats {
	return CacheStats{}
}

// CheckConnection checks if the cache backend is reachable
func (c *InMemoryCache) CheckConnection(_ context.Context) error {
	return nil
}

// ObserveUpstreamLatency is a no-op in Windows stub builds.
func (c *InMemoryCache) ObserveUpstreamLatency(latencySec float64, promptTokens int, prefixHit bool) {
}
