package cache

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type serviceTestStore struct {
	mu          sync.Mutex
	exact       map[string][]byte
	exactLookup atomic.Int64
}

func newServiceTestStore() *serviceTestStore {
	return &serviceTestStore{exact: make(map[string][]byte)}
}

func (s *serviceTestStore) LookupExact(
	_ context.Context,
	lookup ExactLookup,
) (CacheResult, error) {
	s.exactLookup.Add(1)
	key := exactCacheStorageKey(lookup.Identity.Partition.Key(), lookup.Identity.ExactFingerprint)
	s.mu.Lock()
	defer s.mu.Unlock()
	body, ok := s.exact[key]
	return CacheResult{
		ResponseBody: append([]byte(nil), body...),
		Found:        ok,
		HitKind:      HitKindExact,
		Source:       CacheSourceL2,
		AgeKnown:     true,
	}, nil
}

func (s *serviceTestStore) StoreExact(_ context.Context, write CacheWrite) error {
	key := exactCacheStorageKey(write.Identity.Partition.Key(), write.Identity.ExactFingerprint)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.exact[key] = append([]byte(nil), write.ResponseBody...)
	return nil
}

func (s *serviceTestStore) LookupSemantic(
	_ context.Context,
	_ SemanticLookup,
) (SemanticRecall, error) {
	return SemanticRecall{}, nil
}

func (s *serviceTestStore) StoreSemantic(_ context.Context, _ CacheWrite) error {
	return nil
}

func (s *serviceTestStore) Health(context.Context) error { return nil }
func (s *serviceTestStore) Close() error                 { return nil }
func (s *serviceTestStore) Stats(context.Context) (CacheStats, error) {
	return CacheStats{}, nil
}

func (s *serviceTestStore) Capabilities() BackendCapabilities {
	return CapabilitiesForBackend(InMemoryCacheType)
}

func TestResponseCacheServiceUsesBoundedL1(t *testing.T) {
	store := newServiceTestStore()
	service := NewResponseCacheService(store, ResponseCacheServiceOptions{
		L1MaxEntries: 2,
		L1TTL:        time.Minute,
	})
	identity := serviceTestIdentity("a")
	if err := service.StoreExact(context.Background(), CacheWrite{
		Identity:     identity,
		ResponseBody: []byte("cached"),
		TTL:          TTL(time.Minute),
	}); err != nil {
		t.Fatalf("StoreExact() error = %v", err)
	}
	result, err := service.LookupExact(context.Background(), ExactLookup{Identity: identity})
	if err != nil {
		t.Fatalf("LookupExact() error = %v", err)
	}
	if !result.Found || result.Source != CacheSourceL1 {
		t.Fatalf("LookupExact() = %#v, want L1 hit", result)
	}
	if got := store.exactLookup.Load(); got != 0 {
		t.Fatalf("backend lookups = %d, want 0", got)
	}
}

func TestResponseCacheServiceSingleflightCoalescesConcurrentMisses(t *testing.T) {
	store := newServiceTestStore()
	service := NewResponseCacheService(store, ResponseCacheServiceOptions{
		L1MaxEntries:      10,
		L1TTL:             time.Minute,
		SingleflightWait:  time.Second,
		SingleflightLease: time.Second,
	})
	identity := serviceTestIdentity("shared")
	var upstreamCalls atomic.Int64
	var wait sync.WaitGroup
	start := make(chan struct{})
	for range 100 {
		wait.Add(1)
		go func() {
			defer wait.Done()
			<-start
			result, lease, err := service.LookupExactCoalesced(
				context.Background(),
				ExactLookup{Identity: identity},
			)
			if err != nil {
				t.Errorf("LookupExactCoalesced() error = %v", err)
				return
			}
			if result.Found {
				return
			}
			if !lease.Leader {
				t.Errorf("waiter returned a miss without becoming leader")
				return
			}
			upstreamCalls.Add(1)
			time.Sleep(20 * time.Millisecond)
			if err := service.StoreExact(context.Background(), CacheWrite{
				Identity:     lease.Identity,
				ResponseBody: []byte("cached"),
				TTL:          TTL(time.Minute),
			}); err != nil {
				t.Errorf("StoreExact() error = %v", err)
			}
		}()
	}
	close(start)
	wait.Wait()
	if got := upstreamCalls.Load(); got != 1 {
		t.Fatalf("upstream calls = %d, want 1", got)
	}
}

// A leader whose request ends without storing, because it failed, was
// canceled or was not cacheable, gives its miss up when the lease ends, so
// abandoned misses do not accumulate. Within the lease it still leads.
func TestResponseCacheServiceDropsAbandonedSingleflightLeases(t *testing.T) {
	service := NewResponseCacheService(newServiceTestStore(), ResponseCacheServiceOptions{
		SingleflightWait:  time.Second,
		SingleflightLease: 50 * time.Millisecond,
	})
	for i := range 100 {
		_, lease, err := service.LookupExactCoalesced(context.Background(), ExactLookup{Identity: serviceTestIdentity(fmt.Sprint(i))})
		if err != nil || !lease.Leader {
			t.Fatalf("lookup %d: leader = %t, err = %v", i, lease.Leader, err)
		}
	}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, lease, _ := service.LookupExactCoalesced(canceled, ExactLookup{Identity: serviceTestIdentity("0")}); lease.Leader {
		t.Fatal("a second lookup within the lease took over the miss")
	}
	inflight := func() int {
		service.mu.Lock()
		defer service.mu.Unlock()
		return len(service.inflight)
	}
	deadline := time.Now().Add(2 * time.Second)
	for inflight() != 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if got := inflight(); got != 0 {
		t.Fatalf("abandoned misses kept after their lease: %d", got)
	}
}

func TestResponseCacheServiceFlushAdvancesEpoch(t *testing.T) {
	store := newServiceTestStore()
	service := NewResponseCacheService(store, DefaultResponseCacheServiceOptions())
	identity := serviceTestIdentity("epoch")
	if err := service.StoreExact(context.Background(), CacheWrite{
		Identity:     identity,
		ResponseBody: []byte("old"),
		TTL:          TTL(time.Minute),
	}); err != nil {
		t.Fatalf("StoreExact() error = %v", err)
	}
	if _, err := service.Flush(context.Background(), CacheSelector{}); err != nil {
		t.Fatalf("Flush() error = %v", err)
	}
	result, err := service.LookupExact(context.Background(), ExactLookup{Identity: identity})
	if err != nil {
		t.Fatalf("LookupExact() error = %v", err)
	}
	if result.Found {
		t.Fatalf("LookupExact() found stale epoch entry")
	}
}

func TestResponseCacheServiceAdoptEpochsKeepsFlushAcrossRebuild(t *testing.T) {
	ctx := context.Background()
	store := newServiceTestStore()
	previous := NewResponseCacheService(store, DefaultResponseCacheServiceOptions())
	flushed := serviceTestIdentity("flushed")
	invalidated := serviceTestIdentity("invalidated")
	invalidated.Partition.Namespace = "team"
	for _, identity := range []CacheIdentity{flushed, invalidated} {
		if err := previous.StoreExact(ctx, CacheWrite{
			Identity:     identity,
			ResponseBody: []byte("old"),
			TTL:          TTL(time.Minute),
		}); err != nil {
			t.Fatalf("StoreExact() error = %v", err)
		}
	}
	if _, err := previous.Flush(ctx, CacheSelector{}); err != nil {
		t.Fatalf("Flush() error = %v", err)
	}
	partition := invalidated.Partition
	if _, err := previous.Invalidate(ctx, CacheSelector{Partition: &partition}, false); err != nil {
		t.Fatalf("Invalidate() error = %v", err)
	}

	rebuilt := NewResponseCacheService(store, DefaultResponseCacheServiceOptions())
	rebuilt.AdoptEpochs(previous)
	for _, identity := range []CacheIdentity{flushed, invalidated} {
		result, err := rebuilt.LookupExact(ctx, ExactLookup{Identity: identity})
		if err != nil {
			t.Fatalf("LookupExact() error = %v", err)
		}
		if result.Found {
			t.Fatalf("LookupExact(%s) served an entry flushed before the rebuild", identity.ExactFingerprint)
		}
	}
	if got := rebuilt.CurrentEpoch(); got != "1" {
		t.Fatalf("CurrentEpoch() = %q, want 1", got)
	}

	fresh := serviceTestIdentity("fresh")
	if err := rebuilt.StoreExact(ctx, CacheWrite{
		Identity:     fresh,
		ResponseBody: []byte("new"),
		TTL:          TTL(time.Minute),
	}); err != nil {
		t.Fatalf("StoreExact() error = %v", err)
	}
	// A flush that reaches the retired service while the swap completes still applies.
	if _, err := previous.Flush(ctx, CacheSelector{}); err != nil {
		t.Fatalf("Flush() error = %v", err)
	}
	result, err := rebuilt.LookupExact(ctx, ExactLookup{Identity: fresh})
	if err != nil {
		t.Fatalf("LookupExact() error = %v", err)
	}
	if result.Found {
		t.Fatalf("LookupExact() served an entry flushed on the retired service")
	}
}

func TestResponseCacheServiceAdoptEpochsIgnoresNil(t *testing.T) {
	service := NewResponseCacheService(newServiceTestStore(), DefaultResponseCacheServiceOptions())
	service.AdoptEpochs(nil)
	var missing *ResponseCacheService
	missing.AdoptEpochs(service)
	if _, err := service.Flush(context.Background(), CacheSelector{}); err != nil {
		t.Fatalf("Flush() error = %v", err)
	}
	if got := service.CurrentEpoch(); got != "1" {
		t.Fatalf("CurrentEpoch() = %q, want 1", got)
	}
}

func serviceTestIdentity(fingerprint string) CacheIdentity {
	return CacheIdentity{
		Partition: CachePartition{
			Recipe:        "default",
			Decision:      "route",
			RequestModel:  "auto",
			SelectedModel: "model",
			Protocol:      "openai:body",
			Namespace:     "user",
		},
		ExactFingerprint: fingerprint,
	}
}

func BenchmarkResponseCacheServiceL1Lookup(b *testing.B) {
	service := NewResponseCacheService(
		newServiceTestStore(),
		ResponseCacheServiceOptions{L1MaxEntries: 100, L1TTL: time.Minute},
	)
	identity := serviceTestIdentity("benchmark")
	if err := service.StoreExact(context.Background(), CacheWrite{
		Identity:     identity,
		ResponseBody: []byte(`{"ok":true}`),
		TTL:          TTL(time.Minute),
	}); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		result, err := service.LookupExact(context.Background(), ExactLookup{Identity: identity})
		if err != nil || !result.Found {
			b.Fatalf("lookup = %#v, %v", result, err)
		}
	}
}
