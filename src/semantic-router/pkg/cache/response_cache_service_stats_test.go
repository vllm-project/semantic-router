package cache

import (
	"context"
	"strings"
	"testing"
	"time"
)

func statsTestService(t *testing.T, options ResponseCacheServiceOptions) *ResponseCacheService {
	t.Helper()
	backend := NewInMemoryCache(InMemoryCacheOptions{
		Enabled:           true,
		MaxEntries:        16,
		TTLSeconds:        60,
		EmbeddingProvider: cacheTestEmbeddingProvider(),
	})
	t.Cleanup(func() { _ = backend.Close() })
	return NewResponseCacheService(NewLegacyBackendAdapter(backend, InMemoryCacheType), options)
}

// statsTestSemanticLookup does one semantic lookup the way the request path
// does: recall, then record what was served. With serve false the recall's
// candidate is turned down, as when a judge keeps none.
func statsTestSemanticLookup(
	t *testing.T,
	service *ResponseCacheService,
	identity CacheIdentity,
	threshold float32,
	serve bool,
) bool {
	t.Helper()
	start := time.Now()
	candidate, err := semanticHit(service.LookupSemantic(context.Background(), SemanticLookup{
		Identity: identity,
		Bounds:   atThreshold(threshold),
	}))
	if err != nil {
		t.Fatalf("semantic lookup: %v", err)
	}
	served := CacheResult{}
	if serve {
		served = candidate
	}
	service.RecordSemantic(identity, served, nil, start)
	return candidate.Found
}

type statsTestTotals struct {
	hits, misses, exact, semantic int64
	ratio                         float64
}

func statsTestExpect(t *testing.T, service *ResponseCacheService, want statsTestTotals) CacheStats {
	t.Helper()
	stats, err := service.Stats(context.Background())
	if err != nil {
		t.Fatalf("stats: %v", err)
	}
	got := statsTestTotals{
		hits: stats.HitCount, misses: stats.MissCount, exact: stats.ExactHitCount,
		semantic: stats.SemanticHitCount, ratio: stats.HitRatio,
	}
	if got != want {
		t.Fatalf("hit_count, miss_count, exact_hit_count, semantic_hit_count, hit_ratio = %+v, want %+v", got, want)
	}
	return stats
}

// Exact hits are part of hit_count and hit_ratio whether the L1 tier or the
// backend serves them.
func TestResponseCacheServiceStatsCountExactHits(t *testing.T) {
	l1Off := DefaultResponseCacheServiceOptions()
	l1Off.L1MaxEntries = -1
	for _, tier := range []struct {
		name    string
		options ResponseCacheServiceOptions
		l1, l2  int64
	}{
		{name: "l1 on", options: DefaultResponseCacheServiceOptions(), l1: 3},
		{name: "l1 off", options: l1Off, l2: 3},
	} {
		t.Run(tier.name, func(t *testing.T) {
			service := statsTestService(t, tier.options)
			statsTestExpect(t, service, statsTestTotals{})

			identity := CacheIdentity{ExactFingerprint: "example"}
			lookup := ExactLookup{Identity: identity}
			ctx := context.Background()
			if first, err := service.LookupExact(ctx, lookup); err != nil || first.Found {
				t.Fatalf("lookup before the store: found=%t err=%v", first.Found, err)
			}
			write := CacheWrite{Identity: identity, ResponseBody: []byte("answer"), TTL: TTL(time.Minute)}
			if err := service.StoreExact(ctx, write); err != nil {
				t.Fatal(err)
			}
			for i := range 3 {
				if hit, err := service.LookupExact(ctx, lookup); err != nil || !hit.Found {
					t.Fatalf("lookup %d after the store: found=%t err=%v", i+1, hit.Found, err)
				}
			}
			stats := statsTestExpect(t, service, statsTestTotals{hits: 3, misses: 1, exact: 3, ratio: 0.75})
			if stats.L1HitCount != tier.l1 || stats.L2HitCount != tier.l2 {
				t.Fatalf("l1_hit_count=%d l2_hit_count=%d, want %d and %d",
					stats.L1HitCount, stats.L2HitCount, tier.l1, tier.l2)
			}
		})
	}
}

func statsTestQuestion(t *testing.T, service *ResponseCacheService) CacheIdentity {
	t.Helper()
	question := CacheIdentity{
		Partition:     CachePartition{RequestModel: "m"},
		SemanticQuery: "what is the refund window",
	}
	write := CacheWrite{Identity: question, RequestID: "r1", ResponseBody: []byte("answer"), TTL: TTL(time.Minute)}
	if err := service.StoreSemantic(context.Background(), write); err != nil {
		t.Fatal(err)
	}
	return question
}

// Served semantic hits and semantic misses give the same totals as before.
func TestResponseCacheServiceStatsCountSemanticHits(t *testing.T) {
	service := statsTestService(t, DefaultResponseCacheServiceOptions())
	question := statsTestQuestion(t, service)
	for i := range 2 {
		if !statsTestSemanticLookup(t, service, question, -1, true) {
			t.Fatalf("lookup %d: the stored question should be recalled", i+1)
		}
	}
	if statsTestSemanticLookup(t, service, question, 2, true) {
		t.Fatal("no entry can reach similarity 2")
	}
	statsTestExpect(t, service, statsTestTotals{hits: 2, misses: 1, semantic: 2, ratio: 2.0 / 3.0})
}

// A recall whose candidate is not served is a miss in the totals as well. The
// store counts it as a hit, because it counts recalls.
func TestResponseCacheServiceStatsLeaveOutRecallsNotServed(t *testing.T) {
	service := statsTestService(t, DefaultResponseCacheServiceOptions())
	question := statsTestQuestion(t, service)
	if !statsTestSemanticLookup(t, service, question, -1, false) {
		t.Fatal("the stored question should be recalled")
	}
	statsTestExpect(t, service, statsTestTotals{misses: 1})
}

// A semantic lookup that never reaches the store is a miss in hit_ratio as
// well. The adapter turns a query away when the embedding model would read
// only part of it, so the store's own ratio leaves that lookup out.
func TestResponseCacheServiceStatsCountLookupsTheStoreNeverSees(t *testing.T) {
	service := statsTestService(t, DefaultResponseCacheServiceOptions())
	question := statsTestQuestion(t, service)
	if !statsTestSemanticLookup(t, service, question, -1, true) {
		t.Fatal("the stored question should be recalled")
	}
	tooLong := question
	tooLong.SemanticQuery = strings.Repeat("word ", 600)
	if statsTestSemanticLookup(t, service, tooLong, -1, true) {
		t.Fatal("a query longer than the fixture model reads whole should not reach the store")
	}
	statsTestExpect(t, service, statsTestTotals{hits: 1, misses: 1, semantic: 1, ratio: 0.5})
}

// Three requests in the request path's order (exact lookup, then semantic
// lookup): a full miss, an exact hit, and an exact miss served by the
// semantic tier. miss_count counts lookups, so the totals are 2 hits in 5.
func TestResponseCacheServiceStatsCountBothTiers(t *testing.T) {
	service := statsTestService(t, DefaultResponseCacheServiceOptions())
	ctx := context.Background()
	first := CacheIdentity{
		Partition:        CachePartition{RequestModel: "m"},
		SemanticQuery:    "what is the refund window",
		ExactFingerprint: "fp1",
	}
	if r, err := service.LookupExact(ctx, ExactLookup{Identity: first}); err != nil || r.Found {
		t.Fatalf("request 1 exact: found=%t err=%v", r.Found, err)
	}
	if statsTestSemanticLookup(t, service, first, 0.5, true) {
		t.Fatal("request 1: the semantic lookup should miss")
	}
	write := CacheWrite{Identity: first, RequestID: "r1", ResponseBody: []byte("answer"), TTL: TTL(time.Minute)}
	if err := service.StoreExact(ctx, write); err != nil {
		t.Fatal(err)
	}
	if err := service.StoreSemantic(ctx, write); err != nil {
		t.Fatal(err)
	}
	if r, err := service.LookupExact(ctx, ExactLookup{Identity: first}); err != nil || !r.Found {
		t.Fatalf("request 2 exact: found=%t err=%v", r.Found, err)
	}
	third := first
	third.ExactFingerprint = "fp3"
	if r, err := service.LookupExact(ctx, ExactLookup{Identity: third}); err != nil || r.Found {
		t.Fatalf("request 3 exact: found=%t err=%v", r.Found, err)
	}
	if !statsTestSemanticLookup(t, service, third, 0.5, true) {
		t.Fatal("request 3: the semantic lookup should hit")
	}
	statsTestExpect(t, service, statsTestTotals{hits: 2, misses: 3, exact: 1, semantic: 1, ratio: 0.4})
}
