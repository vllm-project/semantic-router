package cache

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

type ResponseCacheServiceOptions struct {
	// EmbeddingIdentity is the verified representation fingerprint of the loaded
	// embedding consumer. Empty preserves unsupported legacy providers only.
	EmbeddingIdentity string
	L1MaxEntries      int
	L1TTL             time.Duration
	SingleflightWait  time.Duration
	SingleflightLease time.Duration
}

func DefaultResponseCacheServiceOptions() ResponseCacheServiceOptions {
	return ResponseCacheServiceOptions{
		L1MaxEntries:      1024,
		L1TTL:             5 * time.Minute,
		SingleflightWait:  250 * time.Millisecond,
		SingleflightLease: 30 * time.Second,
	}
}

type inflightExact struct {
	done      chan struct{}
	expiresAt time.Time
	// expiry ends the lease of a leader that never stores, such as one whose
	// request failed or was canceled.
	expiry *time.Timer
}

type SingleflightLease struct {
	Identity CacheIdentity
	Key      string
	Leader   bool
	// entry is the flight this lease leads. A lease that expires hands the key
	// to a new leader, and releasing the old lease must not end that one.
	entry *inflightExact
}

// responseCacheEpochs holds the flush and invalidation counters that every
// resolved cache key carries. Services built for successive config
// generations share one instance so a reload does not resurrect flushed rows.
type responseCacheEpochs struct {
	mu         sync.Mutex
	global     uint64
	partitions map[string]uint64
}

func newResponseCacheEpochs() *responseCacheEpochs {
	return &responseCacheEpochs{partitions: make(map[string]uint64)}
}

func (e *responseCacheEpochs) current(partitionKey string) (uint64, uint64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.global, e.partitions[partitionKey]
}

func (e *responseCacheEpochs) advance(partition *CachePartition) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if partition == nil {
		e.global++
		return
	}
	e.partitions[partition.Key()]++
}

type ResponseCacheService struct {
	store   TypedCacheStore
	l1      *exactL1
	options ResponseCacheServiceOptions
	epochs  atomic.Pointer[responseCacheEpochs]

	mu       sync.Mutex
	inflight map[string]*inflightExact

	exactHits           atomic.Int64
	semanticHits        atomic.Int64
	l1Hits              atomic.Int64
	l2Hits              atomic.Int64
	misses              atomic.Int64
	singleflightWaiters atomic.Int64
	invalidations       atomic.Int64
	staleMisses         atomic.Int64
	failOpen            atomic.Int64
}

func NewResponseCacheService(
	store TypedCacheStore,
	options ResponseCacheServiceOptions,
) *ResponseCacheService {
	defaults := DefaultResponseCacheServiceOptions()
	if options.L1MaxEntries == 0 {
		options.L1MaxEntries = defaults.L1MaxEntries
	}
	if options.L1TTL == 0 {
		options.L1TTL = defaults.L1TTL
	}
	if options.SingleflightWait == 0 {
		options.SingleflightWait = defaults.SingleflightWait
	}
	if options.SingleflightLease == 0 {
		options.SingleflightLease = defaults.SingleflightLease
	}
	service := &ResponseCacheService{
		store:    store,
		l1:       newExactL1(options.L1MaxEntries, options.L1TTL),
		options:  options,
		inflight: make(map[string]*inflightExact),
	}
	service.epochs.Store(newResponseCacheEpochs())
	return service
}

// AdoptEpochs makes s share previous's flush and invalidation counters, so a
// service rebuilt by a config reload keeps treating flushed entries as misses.
func (s *ResponseCacheService) AdoptEpochs(previous *ResponseCacheService) {
	if s == nil || previous == nil || s == previous {
		return
	}
	s.epochs.Store(previous.epochs.Load())
}

func (s *ResponseCacheService) ResolveIdentity(identity CacheIdentity) CacheIdentity {
	if identity.Partition.epochResolved {
		if identity.Partition.resolvedEmbeddingIdentity == s.options.EmbeddingIdentity {
			return identity
		}
		// A lease/identity from another loaded representation cannot bypass
		// isolation merely because that other service already resolved it.
		identity.Partition.Epoch = identity.Partition.configuredEpoch
	}
	partitionKey := identity.Partition.Key()
	globalEpoch, partitionEpoch := s.epochs.Load().current(partitionKey)
	configuredEpoch := identity.Partition.Epoch
	identity.Partition.configuredEpoch = configuredEpoch
	identity.Partition.resolvedEmbeddingIdentity = s.options.EmbeddingIdentity
	if s.options.EmbeddingIdentity != "" {
		configuredEpoch = CombineFingerprints(configuredEpoch, s.options.EmbeddingIdentity)
	}
	identity.Partition.Epoch = fmt.Sprintf(
		"%s:g%d:p%d",
		configuredEpoch,
		globalEpoch,
		partitionEpoch,
	)
	identity.Partition.epochResolved = true
	return identity
}

func (s *ResponseCacheService) LookupExact(
	ctx context.Context,
	lookup ExactLookup,
) (result CacheResult, err error) {
	start := time.Now()
	defer func() {
		s.recordOperation("lookup_exact", lookup.Identity, result, err, start)
	}()
	if s == nil || s.store == nil {
		return CacheResult{HitKind: HitKindMiss}, nil
	}
	lookup.Identity = s.ResolveIdentity(lookup.Identity)
	key := exactCacheStorageKey(
		lookup.Identity.Partition.Key(),
		lookup.Identity.ExactFingerprint,
	)
	if l1Result, ok := s.l1.get(key, lookup.MaxAge); ok {
		s.exactHits.Add(1)
		s.l1Hits.Add(1)
		return l1Result, nil
	}
	result, err = s.store.LookupExact(ctx, lookup)
	if errors.Is(err, ErrUnsupported) {
		return CacheResult{HitKind: HitKindMiss}, nil
	}
	if err != nil {
		s.failOpen.Add(1)
		return CacheResult{}, err
	}
	if result.Found && lookup.MaxAge != nil &&
		(!result.AgeKnown || result.Age > *lookup.MaxAge) {
		s.staleMisses.Add(1)
		result = CacheResult{HitKind: HitKindMiss}
	}
	if !result.Found {
		s.misses.Add(1)
		result.HitKind = HitKindMiss
		return result, nil
	}
	result.HitKind = HitKindExact
	result.Source = CacheSourceL2
	s.exactHits.Add(1)
	s.l2Hits.Add(1)
	ttl := DefaultTTL()
	if !result.ExpiresAt.IsZero() {
		ttl = TTL(time.Until(result.ExpiresAt))
	}
	// Promotion retains the backend's age, including unknown age, and expiry.
	s.l1.put(key, result, ttl)
	return result, nil
}

func (s *ResponseCacheService) LookupExactCoalesced(
	ctx context.Context,
	lookup ExactLookup,
) (CacheResult, SingleflightLease, error) {
	lookup.Identity = s.ResolveIdentity(lookup.Identity)
	result, err := s.LookupExact(ctx, lookup)
	if err != nil || result.Found {
		return result, SingleflightLease{Identity: lookup.Identity}, err
	}
	key := exactCacheStorageKey(
		lookup.Identity.Partition.Key(),
		lookup.Identity.ExactFingerprint,
	)
	leader, entry := s.acquireSingleflight(key)
	done := entry.done
	lease := SingleflightLease{
		Identity: lookup.Identity,
		Key:      key,
		Leader:   leader,
		entry:    entry,
	}
	if leader {
		return result, lease, nil
	}
	s.singleflightWaiters.Add(1)
	backend := string(s.Capabilities().Backend)
	timer := time.NewTimer(s.options.SingleflightWait)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		s.failOpen.Add(1)
		metrics.RecordResponseCacheSingleflightWaiter(backend, "canceled")
		return result, lease, nil
	case <-timer.C:
		s.failOpen.Add(1)
		metrics.RecordResponseCacheSingleflightWaiter(backend, "timeout")
		return result, lease, nil
	case <-done:
		metrics.RecordResponseCacheSingleflightWaiter(backend, "completed")
		retry, retryErr := s.LookupExact(ctx, lookup)
		return retry, lease, retryErr
	}
}

// ReleaseLease completes a lookup lease whose request will not store, so
// followers proceed to the upstream instead of waiting out the lease. It is
// safe to call for every lease: a follower's or a hit's lease holds no key,
// and a key the store already completed is no longer inflight.
func (s *ResponseCacheService) ReleaseLease(lease SingleflightLease) {
	if s == nil || !lease.Leader || lease.Key == "" {
		return
	}
	s.completeSingleflight(lease.Key, lease.entry)
}

func (s *ResponseCacheService) StoreExact(ctx context.Context, write CacheWrite) error {
	if s == nil || s.store == nil {
		return nil
	}
	write.Identity = s.ResolveIdentity(write.Identity)
	key := exactCacheStorageKey(
		write.Identity.Partition.Key(),
		write.Identity.ExactFingerprint,
	)
	defer s.completeSingleflight(key, nil)
	if write.TTL.NoStore {
		return nil
	}
	start := time.Now()
	if err := s.store.StoreExact(ctx, write); err != nil && !errors.Is(err, ErrUnsupported) {
		s.failOpen.Add(1)
		s.recordOperation("store_exact", write.Identity, CacheResult{}, err, start)
		return err
	}
	s.l1.put(key, CacheResult{ResponseBody: write.ResponseBody, AgeKnown: true}, write.TTL)
	s.recordOperation("store_exact", write.Identity, CacheResult{}, nil, start)
	return nil
}

// LookupSemantic recalls the fresh cached entries most similar to the
// lookup's query, within its bounds, most similar first. A caller serves at
// most one of them and counts the lookup with RecordSemantic.
func (s *ResponseCacheService) LookupSemantic(
	ctx context.Context,
	lookup SemanticLookup,
) (SemanticRecall, error) {
	if s == nil || s.store == nil {
		return SemanticRecall{}, nil
	}
	lookup.Identity = s.ResolveIdentity(lookup.Identity)
	recall, err := s.store.LookupSemantic(ctx, lookup)
	if err != nil {
		s.failOpen.Add(1)
		return SemanticRecall{}, err
	}
	fresh := recall.Candidates[:0]
	for _, candidate := range recall.Candidates {
		if lookup.MaxAge != nil && (!candidate.AgeKnown || candidate.Age > *lookup.MaxAge) {
			continue
		}
		candidate.HitKind, candidate.Source = HitKindSemantic, CacheSourceL2
		fresh = append(fresh, candidate)
	}
	if len(fresh) == 0 && len(recall.Candidates) > 0 {
		s.staleMisses.Add(1)
	}
	recall.Candidates = fresh
	return recall, nil
}

// RecordSemantic counts one semantic lookup that began at start by what it
// served: hit, or a miss when hit is not found.
func (s *ResponseCacheService) RecordSemantic(identity CacheIdentity, hit CacheResult, err error, start time.Time) {
	if s == nil {
		return
	}
	switch {
	case err != nil:
	case hit.Found:
		s.semanticHits.Add(1)
		s.l2Hits.Add(1)
		if adapter, ok := s.store.(*LegacyBackendAdapter); ok {
			adapter.servedSemantic(hit)
		}
	default:
		hit.HitKind = HitKindMiss
		s.misses.Add(1)
	}
	s.recordOperation("lookup_semantic", identity, hit, err, start)
}

func (s *ResponseCacheService) StoreSemantic(ctx context.Context, write CacheWrite) error {
	if s == nil || s.store == nil || write.TTL.NoStore {
		return nil
	}
	write.Identity = s.ResolveIdentity(write.Identity)
	start := time.Now()
	if err := s.store.StoreSemantic(ctx, write); err != nil {
		s.failOpen.Add(1)
		s.recordOperation("store_semantic", write.Identity, CacheResult{}, err, start)
		return err
	}
	s.recordOperation("store_semantic", write.Identity, CacheResult{}, nil, start)
	return nil
}

func (s *ResponseCacheService) Health(ctx context.Context) error {
	if s == nil || s.store == nil {
		return nil
	}
	return s.store.Health(ctx)
}

func (s *ResponseCacheService) Capabilities() BackendCapabilities {
	if s == nil || s.store == nil {
		return BackendCapabilities{}
	}
	capabilities := s.store.Capabilities()
	if s.l1 != nil && s.l1.maxEntries > 0 {
		capabilities.Exact = true
	}
	return capabilities
}

func (s *ResponseCacheService) Stats(ctx context.Context) (CacheStats, error) {
	if s == nil || s.store == nil {
		return CacheStats{}, nil
	}
	stats, err := s.store.Stats(ctx)
	if err != nil {
		return CacheStats{}, err
	}
	stats.ExactHitCount = s.exactHits.Load()
	stats.SemanticHitCount = s.semanticHits.Load()
	stats.L1HitCount = s.l1Hits.Load()
	stats.L2HitCount = s.l2Hits.Load()
	stats.MissCount = s.misses.Load()
	// The totals come from the same counters as the breakdown above. The
	// store's own hit counters only see its similarity search: they miss
	// every exact hit, whichever tier serves it, and count a recall as a hit
	// even when none of its candidates is served.
	stats.HitCount = stats.ExactHitCount + stats.SemanticHitCount
	stats.HitRatio = 0
	if lookups := stats.HitCount + stats.MissCount; lookups > 0 {
		stats.HitRatio = float64(stats.HitCount) / float64(lookups)
	}
	stats.SingleflightWaiters = s.singleflightWaiters.Load()
	stats.InvalidationCount = s.invalidations.Load()
	stats.StaleMissCount = s.staleMisses.Load()
	stats.FailOpenCount = s.failOpen.Load()
	stats.L1Entries = s.l1.len()
	return stats, nil
}

// Invalidate advances the epoch of one partition, which turns its entries
// into misses. Advancing the global epoch is Flush's: a selector without a
// partition is refused. No backend counts a partition's entries, so the
// result says the count is unknown.
func (s *ResponseCacheService) Invalidate(
	_ context.Context,
	selector CacheSelector,
	dryRun bool,
) (InvalidationResult, error) {
	if selector.Partition == nil {
		return InvalidationResult{}, fmt.Errorf("invalidation requires selector.partition; flush advances the global epoch")
	}
	result := InvalidationResult{DryRun: dryRun, CountUnknown: true}
	if dryRun {
		metrics.RecordResponseCacheInvalidation(string(s.Capabilities().Backend), "invalidate", true)
		return result, nil
	}
	s.epochs.Load().advance(selector.Partition)
	s.l1.clear()
	s.invalidations.Add(1)
	metrics.RecordResponseCacheInvalidation(string(s.Capabilities().Backend), "invalidate", false)
	return result, nil
}

func (s *ResponseCacheService) Flush(
	_ context.Context,
	selector CacheSelector,
) (InvalidationResult, error) {
	s.epochs.Load().advance(selector.Partition)
	s.l1.clear()
	s.invalidations.Add(1)
	metrics.RecordResponseCacheInvalidation(string(s.Capabilities().Backend), "flush", false)
	return InvalidationResult{CountUnknown: true}, nil
}

func (s *ResponseCacheService) CurrentEpoch() string {
	if s == nil {
		return "0"
	}
	global, _ := s.epochs.Load().current("")
	return strconv.FormatUint(global, 10)
}

func (s *ResponseCacheService) recordOperation(
	operation string,
	identity CacheIdentity,
	result CacheResult,
	err error,
	start time.Time,
) {
	if s == nil {
		return
	}
	status := "success"
	if err != nil {
		status = "error"
	} else if operation == "lookup_exact" || operation == "lookup_semantic" {
		if result.Found {
			status = "hit"
		} else {
			status = "miss"
		}
	}
	backend := string(s.Capabilities().Backend)
	metrics.RecordResponseCacheOperation(
		backend,
		operation,
		identity.Partition.Protocol,
		string(result.HitKind),
		string(result.Source),
		status,
		time.Since(start).Seconds(),
	)
	if result.Found && result.AgeKnown {
		metrics.RecordResponseCacheEntryAge(
			backend,
			string(result.HitKind),
			string(result.Source),
			result.Age.Seconds(),
		)
	}
}

func (s *ResponseCacheService) acquireSingleflight(key string) (bool, *inflightExact) {
	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	if active, ok := s.inflight[key]; ok {
		if now.Before(active.expiresAt) {
			return false, active
		}
		s.endSingleflightLocked(key, active)
	}
	active := &inflightExact{
		done:      make(chan struct{}),
		expiresAt: now.Add(s.options.SingleflightLease),
	}
	active.expiry = time.AfterFunc(s.options.SingleflightLease, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.inflight[key] == active {
			s.endSingleflightLocked(key, active)
		}
	})
	s.inflight[key] = active
	return true, active
}

// completeSingleflight ends key's flight. A nil entry ends whichever flight
// holds the key, which only the store path does: it runs after the write, so
// waking a newer leader's waiters early costs them one more lookup, not a
// wrong answer. A lease release names its own entry and leaves a newer
// leader's flight alone.
func (s *ResponseCacheService) completeSingleflight(key string, entry *inflightExact) {
	s.mu.Lock()
	defer s.mu.Unlock()
	active, ok := s.inflight[key]
	if !ok || (entry != nil && active != entry) {
		return
	}
	s.endSingleflightLocked(key, active)
}

// endSingleflightLocked wakes key's waiters and removes its entry. Callers
// hold s.mu.
func (s *ResponseCacheService) endSingleflightLocked(key string, active *inflightExact) {
	active.expiry.Stop()
	close(active.done)
	delete(s.inflight, key)
}
