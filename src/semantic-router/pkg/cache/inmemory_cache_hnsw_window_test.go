//go:build !windows

package cache

import (
	"fmt"
	"testing"
)

// A same-model entry above the threshold is a hit even when the default KNN
// window is filled by entries the eligibility gate drops (here, another model's
// entries): the linear rescan protects every rejection the window absorbed, not
// only a lexical-polarity one.
func TestHNSWLookupFindsAHitWhenOtherModelsFillTheWindow(t *testing.T) {
	const threshold = float32(0.8)
	const sameModelEntries = 55 // more than the default efSearch window of 50
	newCache := func(useHNSW bool) *InMemoryCache {
		c := NewInMemoryCache(InMemoryCacheOptions{
			EmbeddingProvider:   cacheTestEmbeddingProvider(),
			Enabled:             true,
			SimilarityThreshold: threshold,
			MaxEntries:          64,
			TTLSeconds:          0,
			UseHNSW:             useHNSW,
			EmbeddingDeployment: "vela-embedding",
		})
		// 55 model-a entries rank above the model-b entry, so the default
		// 50-entry KNN window holds only model-a entries.
		for i := range sameModelEntries {
			c.entries = append(c.entries, CacheEntry{
				RequestID:    fmt.Sprintf("a-%d", i),
				Model:        "model-a",
				Query:        fmt.Sprintf("a model-a question %d", i),
				ResponseBody: []byte("A"),
				Embedding:    []float32{0.999 - float32(i)*0.002, 0},
			})
		}
		c.entries = append(c.entries, CacheEntry{
			RequestID:    "b-valid",
			Model:        "model-b",
			Query:        "the actual question",
			ResponseBody: []byte("B"),
			Embedding:    []float32{0.85, 0},
		})
		c.hnswNeedsRebuild = true
		return c
	}

	const query = "the actual question"
	queryEmbedding := []float32{1, 0}
	bounds := SimilarityBounds{MinSimilarity: threshold, TopK: 1}

	t.Run("linear", func(t *testing.T) {
		c := newCache(false)
		defer c.Close()
		result := c.runFindSimilarEmbeddingSearch(queryEmbedding, "model-b", query, bounds, CacheScopeNamespaceOf(query))
		if len(result.hits) != 1 || string(result.hits[0].entry.ResponseBody) != "B" {
			t.Fatalf("linear scan: %+v, want the model-b entry above threshold", result)
		}
	})

	t.Run("hnsw", func(t *testing.T) {
		c := newCache(true)
		defer c.Close()
		result := c.runFindSimilarEmbeddingSearch(queryEmbedding, "model-b", query, bounds, CacheScopeNamespaceOf(query))
		if len(result.hits) != 1 || string(result.hits[0].entry.ResponseBody) != "B" {
			t.Fatalf("HNSW scan: hits=%d polarityRejected=%v, want the model-b entry (similarity %.2f) above threshold %.2f; the default KNN window held only other models' entries and no linear fallback ran",
				len(result.hits), result.polarityRejected, 0.85, threshold)
		}
	})
}
