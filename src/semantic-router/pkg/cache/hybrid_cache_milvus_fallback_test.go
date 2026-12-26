//go:build !windows

package cache

import (
	"context"
	"testing"
	"time"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
)

// LookupSimilar documents that hits come "from the HNSW candidates when they
// fill TopK, else from Milvus, which holds every entry". The in-memory index is
// a bounded subset of Milvus (startup rebuild truncates at max_memory_entries,
// and runtime eviction keeps a slot cap), so an above-threshold entry can live
// only in Milvus; a lookup must fall back when HNSW returns no candidate.
func TestHybridLookupFallsBackToMilvusWithoutCandidates(t *testing.T) {
	const threshold = float32(0.8)
	const query = "what is semantic routing"

	milvus := &MilvusCache{
		enabled:             true,
		config:              milvusCacheTestConfig("Strong"),
		embeddingDeployment: "qwen3-embedding",
		embeddingProvider:   cacheTestEmbeddingProvider(),
		searchFn: func(context.Context, string, []float32) ([]client.SearchResult, error) {
			return []client.SearchResult{{
				ResultCount: 1,
				Scores:      []float32{0.95},
				Fields: client.ResultSet{
					entity.NewColumnVarChar("query", []string{query}),
					entity.NewColumnVarChar("response_body", []string{`{"answer":"from-milvus"}`}),
					entity.NewColumnInt64("timestamp", []int64{time.Now().Unix()}),
					entity.NewColumnInt64("expires_at", []int64{0}),
				},
			}}, nil
		},
	}

	direct, err := milvus.LookupSimilarWithThreshold(context.Background(), "model-a", query, threshold)
	if err != nil || !direct.Found {
		t.Fatalf("milvus lookup: found=%v err=%v, want the stored entry", direct.Found, err)
	}

	hybrid := newTestHybridCache(8)
	hybrid.milvusCache = milvus // in-memory index is empty: no rebuild, no eviction

	got, err := hybrid.LookupSimilarWithThreshold(context.Background(), "model-a", query, threshold)
	if err != nil {
		t.Fatalf("hybrid lookup: %v", err)
	}
	if !got.Found {
		t.Fatalf("hybrid lookup missed the entry Milvus holds: %+v", got)
	}
}
