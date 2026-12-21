//go:build !windows

package cache

import (
	"bytes"
	"context"
	"fmt"
	"runtime"
	"testing"
	"time"
)

// These tests drive the in-memory exact tier through ResponseCacheService,
// the entry point the router uses for `mode: exact`, `exact_then_semantic`
// and `personalized.mode: exact`. The service L1 is turned off so the store
// itself is what is measured; in production the L1 holds at most 1024
// entries for 5 minutes and does not change the outcome.

func exactReproService(t *testing.T, maxEntries int) (*ResponseCacheService, *InMemoryCache) {
	t.Helper()
	store := NewInMemoryCache(InMemoryCacheOptions{Enabled: true, TTLSeconds: 3600, MaxEntries: maxEntries})
	t.Cleanup(func() { _ = store.Close() })
	service := NewResponseCacheService(
		NewLegacyBackendAdapter(store, InMemoryCacheType),
		ResponseCacheServiceOptions{L1MaxEntries: -1},
	)
	return service, store
}

func exactReproIdentity(user string, fingerprint string) CacheIdentity {
	return CacheIdentity{
		Partition: CachePartition{
			Recipe: "default", Decision: "general", RequestModel: "auto",
			SelectedModel: "gemini-2.5-flash", Protocol: "openai:body",
			Namespace: UserScopeNamespace("user:" + user),
		},
		ExactFingerprint: fingerprint,
	}
}

func exactReproStore(t *testing.T, service *ResponseCacheService, user, fingerprint string, body []byte, ttl time.Duration) {
	t.Helper()
	if err := service.StoreExact(context.Background(), CacheWrite{
		Identity:     exactReproIdentity(user, fingerprint),
		RequestID:    fingerprint,
		ResponseBody: body,
		TTL:          TTL(ttl),
	}); err != nil {
		t.Fatal(err)
	}
}

func exactResident(store *InMemoryCache) int {
	store.mu.RLock()
	defer store.mu.RUnlock()
	return len(store.exactEntries)
}

func heapMiB() float64 {
	runtime.GC()
	var stats runtime.MemStats
	runtime.ReadMemStats(&stats)
	return float64(stats.HeapAlloc) / (1 << 20)
}

// max_entries: 0 (unlimited): expired exact entries must not stay resident.
// 20,000 users each cache one 4 KiB answer for 1 s, an operator flushes the
// cache, and traffic continues. Nothing can look the old keys up again, so
// only a sweep can reclaim them.
func TestInMemoryExactTierReclaimsExpiredEntries(t *testing.T) {
	service, store := exactReproService(t, 0)
	body := bytes.Repeat([]byte("x"), 4<<10)
	before := heapMiB()

	for i := 0; i < 20000; i++ {
		exactReproStore(t, service, fmt.Sprintf("u%d", i), fmt.Sprintf("old-%d", i), body, time.Second)
	}
	if _, err := service.Flush(context.Background(), CacheSelector{}); err != nil {
		t.Fatal(err)
	}
	time.Sleep(1500 * time.Millisecond) // every old entry is now past its TTL

	for i := 0; i < 512; i++ {
		exactReproStore(t, service, fmt.Sprintf("u%d", i), fmt.Sprintf("new-%d", i), body, time.Hour)
	}

	resident := exactResident(store)
	t.Logf("resident exact entries: %d, retained heap: %.1f MiB", resident, heapMiB()-before)
	if resident != 512 {
		t.Fatalf("expected the 512 live entries to be resident, got %d: %d expired 4 KiB answers are still in memory",
			resident, resident-512)
	}
}

// At max_entries, a write must evict expired entries before live ones.
// 500 expired + 500 live fill a 1,000-entry tier, then 500 new answers are
// written. Every new write has an expired entry to take, so no live answer
// may be lost.
func TestInMemoryExactTierEvictsExpiredBeforeLive(t *testing.T) {
	service, _ := exactReproService(t, 1000)
	body := []byte(`{"answer":"cached"}`)
	for i := 0; i < 500; i++ {
		exactReproStore(t, service, "alice", fmt.Sprintf("expired-%d", i), body, time.Second)
		exactReproStore(t, service, "alice", fmt.Sprintf("live-%d", i), body, time.Hour)
	}
	time.Sleep(1500 * time.Millisecond)
	for i := 0; i < 500; i++ {
		exactReproStore(t, service, "alice", fmt.Sprintf("new-%d", i), body, time.Hour)
	}

	lost := 0
	for i := 0; i < 500; i++ {
		result, err := service.LookupExact(context.Background(), ExactLookup{Identity: exactReproIdentity("alice", fmt.Sprintf("live-%d", i))})
		if err != nil {
			t.Fatal(err)
		}
		if !result.Found {
			lost++
		}
	}
	if lost != 0 {
		t.Fatalf("%d of 500 live answers were evicted while expired entries stayed resident", lost)
	}
}

// Replacing an answer under an existing key of a full tier must not evict
// another entry.
func TestInMemoryExactTierOverwriteEvictsNothing(t *testing.T) {
	service, store := exactReproService(t, 1000)
	body := []byte(`{"answer":"cached"}`)
	for i := 0; i < 1000; i++ {
		exactReproStore(t, service, "alice", fmt.Sprintf("key-%d", i), body, time.Hour)
	}
	exactReproStore(t, service, "alice", "key-0", []byte(`{"answer":"refreshed"}`), time.Hour)
	if resident := exactResident(store); resident != 1000 {
		t.Fatalf("overwriting an existing key of a full tier evicted %d unrelated answer(s)", 1000-resident)
	}
}

// With the store TTL off (no cleanup ticker), an exact entry with its own TTL
// must be reclaimed at its expiry, without a lookup or further writes.
func TestInMemoryExactTierReclaimsExpiredEntriesWithoutTraffic(t *testing.T) {
	store := NewInMemoryCache(InMemoryCacheOptions{Enabled: true})
	t.Cleanup(func() { _ = store.Close() })
	for i := 0; i < 10; i++ {
		if err := store.AddExact(context.Background(), "p", fmt.Sprintf("fp-%d", i), []byte("answer"), 1); err != nil {
			t.Fatal(err)
		}
	}

	deadline := time.Now().Add(3 * time.Second)
	for exactResident(store) > 0 && time.Now().Before(deadline) {
		time.Sleep(50 * time.Millisecond)
	}
	if resident := exactResident(store); resident != 0 {
		t.Fatalf("%d expired exact entries are still resident 2 s after their TTL with no traffic", resident)
	}
}

// BenchmarkInMemoryExactInsertFullLiveCache measures new-key inserts into a
// full exact tier whose entries are all live.
func BenchmarkInMemoryExactInsertFullLiveCache(b *testing.B) {
	const capacity = 10000
	store := NewInMemoryCache(InMemoryCacheOptions{Enabled: true, MaxEntries: capacity})
	b.Cleanup(func() { _ = store.Close() })
	ctx := context.Background()
	body := []byte(`{"answer":"cached"}`)
	for i := 0; i < capacity; i++ {
		if err := store.AddExact(ctx, "p", fmt.Sprintf("seed-%d", i), body, 3600); err != nil {
			b.Fatal(err)
		}
	}
	keys := make([]string, b.N)
	for i := range keys {
		keys[i] = fmt.Sprintf("new-%d", i)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := store.AddExact(ctx, "p", keys[i], body, 3600); err != nil {
			b.Fatal(err)
		}
	}
}

// One sweep must delete only a bounded batch while it holds the write lock,
// and the rest of the backlog must still be reclaimed without traffic.
func TestInMemoryExactTierSweepWorkIsBounded(t *testing.T) {
	store := NewInMemoryCache(InMemoryCacheOptions{Enabled: true})
	t.Cleanup(func() { _ = store.Close() })
	const backlog = 4 * exactSweepBatch

	store.mu.Lock()
	past := time.Now().Add(-time.Second)
	for i := 0; i < backlog; i++ {
		store.storeExactLocked(fmt.Sprintf("expired-%d", i), exactMemoryEntry{expiresAt: past})
	}
	store.sweepExpiredExactLocked(time.Now())
	left := len(store.exactEntries)
	store.mu.Unlock()
	if want := backlog - exactSweepBatch; left != want {
		t.Fatalf("one sweep left %d entries, want %d", left, want)
	}

	deadline := time.Now().Add(3 * time.Second)
	for exactResident(store) > 0 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if resident := exactResident(store); resident != 0 {
		t.Fatalf("%d expired exact entries are still resident", resident)
	}
}

// BenchmarkInMemoryExactSweepStaggeredExpiry measures the sweep run when one
// entry expires while 100,000 long-lived entries are resident, which is what
// each of a series of staggered expirations costs under the write lock.
func BenchmarkInMemoryExactSweepStaggeredExpiry(b *testing.B) {
	store := NewInMemoryCache(InMemoryCacheOptions{Enabled: true})
	b.Cleanup(func() { _ = store.Close() })
	for i := 0; i < 100000; i++ {
		if err := store.AddExact(context.Background(), "p", fmt.Sprintf("long-%d", i), []byte("answer"), 3600); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		store.mu.Lock()
		store.storeExactLocked("short", exactMemoryEntry{expiresAt: time.Now().Add(-time.Second)})
		store.sweepExpiredExactLocked(time.Now())
		store.mu.Unlock()
	}
}
