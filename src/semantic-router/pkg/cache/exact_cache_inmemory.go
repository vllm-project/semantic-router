//go:build !windows

package cache

import (
	"container/heap"
	"context"
	"time"
)

type exactMemoryEntry struct {
	responseBody []byte
	storedAt     time.Time
	expiresAt    time.Time
	expiry       *exactExpiry // nil when the entry never expires
}

// exactSweepBatch caps the entries one sweep deletes while holding the write
// lock. A larger backlog is finished by follow-up sweeps.
const exactSweepBatch = 128

type exactExpiry struct {
	key       string
	expiresAt time.Time
	index     int // position in the heap
}

// exactExpiryHeap orders the expiring exact entries by expiry, earliest first,
// so a sweep reaches the expired ones without scanning the live ones.
type exactExpiryHeap []*exactExpiry

func (h exactExpiryHeap) Len() int           { return len(h) }
func (h exactExpiryHeap) Less(i, j int) bool { return h[i].expiresAt.Before(h[j].expiresAt) }
func (h exactExpiryHeap) Swap(i, j int) {
	h[i], h[j] = h[j], h[i]
	h[i].index, h[j].index = i, j
}

func (h *exactExpiryHeap) Push(x any) {
	item := x.(*exactExpiry)
	item.index = len(*h)
	*h = append(*h, item)
}

func (h *exactExpiryHeap) Pop() any {
	old := *h
	item := old[len(old)-1]
	old[len(old)-1] = nil
	*h = old[:len(old)-1]
	return item
}

// FindExact returns a response without running embedding inference.
func (c *InMemoryCache) FindExact(ctx context.Context, partition string, fingerprint string) (LookupResult, error) {
	if !c.enabled || fingerprint == "" {
		return LookupResult{}, nil
	}
	if err := ctxErr(ctx); err != nil {
		return LookupResult{}, err
	}
	key := exactCacheStorageKey(partition, fingerprint)
	c.mu.RLock()
	entry, ok := c.exactEntries[key]
	c.mu.RUnlock()
	if !ok {
		return LookupResult{}, nil
	}
	if !entry.expiresAt.IsZero() && time.Now().After(entry.expiresAt) {
		c.mu.Lock()
		current, exists := c.exactEntries[key]
		if !exists {
			c.mu.Unlock()
			return LookupResult{}, nil
		}
		if !current.expiresAt.IsZero() && time.Now().After(current.expiresAt) {
			c.deleteExactLocked(key)
			c.mu.Unlock()
			return LookupResult{}, nil
		}
		result := lookupResultFromTimestamps(append([]byte(nil), current.responseBody...), 1, current.storedAt, current.expiresAt)
		c.mu.Unlock()
		return result, nil
	}
	return lookupResultFromTimestamps(append([]byte(nil), entry.responseBody...), 1, entry.storedAt, entry.expiresAt), nil
}

// AddExact stores a complete exact response under the normalized request hash.
// It rechecks cancellation under the lock so cancelled writes publish nothing.
func (c *InMemoryCache) AddExact(
	ctx context.Context,
	partition string,
	fingerprint string,
	responseBody []byte,
	ttlSeconds int,
) error {
	if !c.enabled || fingerprint == "" || ttlSeconds == 0 {
		return nil
	}
	if err := ctxErr(ctx); err != nil {
		return err
	}
	effectiveTTL := effectiveExactTTL(ttlSeconds, c.ttlSeconds)
	entry := exactMemoryEntry{
		responseBody: append([]byte(nil), responseBody...),
		storedAt:     time.Now(),
	}
	if effectiveTTL > 0 {
		entry.expiresAt = time.Now().Add(time.Duration(effectiveTTL) * time.Second)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := ctxErr(ctx); err != nil {
		return err
	}
	key := exactCacheStorageKey(partition, fingerprint)
	if _, replacing := c.exactEntries[key]; !replacing &&
		c.maxEntries > 0 && len(c.exactEntries) >= c.maxEntries {
		c.evictExactLocked(time.Now())
	}
	c.storeExactLocked(key, entry)
	return nil
}

// storeExactLocked stores entry under key and tracks its expiry. Caller must
// hold the write lock.
func (c *InMemoryCache) storeExactLocked(key string, entry exactMemoryEntry) {
	c.deleteExactLocked(key)
	if !entry.expiresAt.IsZero() {
		entry.expiry = &exactExpiry{key: key, expiresAt: entry.expiresAt}
		heap.Push(&c.exactExpiries, entry.expiry)
	}
	c.exactEntries[key] = entry
	c.scheduleExactSweepLocked()
}

// deleteExactLocked removes key and its tracked expiry. Caller must hold the
// write lock.
func (c *InMemoryCache) deleteExactLocked(key string) {
	if entry, ok := c.exactEntries[key]; ok && entry.expiry != nil {
		heap.Remove(&c.exactExpiries, entry.expiry.index)
	}
	delete(c.exactEntries, key)
}

// scheduleExactSweepLocked makes sure a sweep runs once the earliest tracked
// entry has expired, so expired entries are reclaimed without a lookup or
// further writes. Caller must hold the write lock.
func (c *InMemoryCache) scheduleExactSweepLocked() {
	if c.exactClosed || len(c.exactExpiries) == 0 {
		return
	}
	next := c.exactExpiries[0].expiresAt
	if !c.exactNextSweep.IsZero() && !next.Before(c.exactNextSweep) {
		return
	}
	c.exactNextSweep = next
	// A sweep deletes an entry once now is after its expiry; the extra
	// millisecond keeps the timer from firing at the boundary.
	delay := time.Until(next) + time.Millisecond
	if c.exactSweepTimer == nil {
		c.exactSweepTimer = time.AfterFunc(delay, c.runExactSweep)
		return
	}
	c.exactSweepTimer.Reset(delay)
}

// runExactSweep is the expiry timer's callback.
func (c *InMemoryCache) runExactSweep() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.exactClosed {
		return
	}
	c.exactNextSweep = time.Time{}
	c.sweepExpiredExactLocked(time.Now())
}

// sweepExpiredExactLocked deletes up to exactSweepBatch expired exact entries,
// earliest first, and schedules the next sweep. Entries left over are already
// due, so that sweep runs as soon as the lock is released. Caller must hold
// the write lock.
func (c *InMemoryCache) sweepExpiredExactLocked(now time.Time) {
	for removed := 0; removed < exactSweepBatch && c.hasExpiredExactLocked(now); removed++ {
		c.deleteExactLocked(c.exactExpiries[0].key)
	}
	c.scheduleExactSweepLocked()
}

func (c *InMemoryCache) hasExpiredExactLocked(now time.Time) bool {
	return len(c.exactExpiries) > 0 && now.After(c.exactExpiries[0].expiresAt)
}

// evictExactLocked makes room for one exact entry. An expired entry goes
// first; only when none has expired does a live entry make way. Caller must
// hold the write lock.
func (c *InMemoryCache) evictExactLocked(now time.Time) {
	if c.hasExpiredExactLocked(now) {
		c.deleteExactLocked(c.exactExpiries[0].key)
		return
	}
	for key := range c.exactEntries {
		c.deleteExactLocked(key)
		break
	}
}
