//go:build !windows

package cache

import (
	"context"
	"time"
)

type exactMemoryEntry struct {
	responseBody []byte
	storedAt     time.Time
	expiresAt    time.Time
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
		delete(c.exactEntries, key)
		c.mu.Unlock()
		return LookupResult{}, nil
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
	now := time.Now()
	c.exactWrites++
	if c.exactWrites%exactSweepInterval == 0 {
		c.sweepExpiredExactLocked(now)
	}
	if _, replacing := c.exactEntries[key]; !replacing &&
		c.maxEntries > 0 && len(c.exactEntries) >= c.maxEntries {
		c.evictExactLocked(now)
	}
	c.exactEntries[key] = entry
	return nil
}

// exactSweepInterval is how many exact writes pass between sweeps of expired
// exact entries, so an entry nobody looks up again cannot stay resident when
// max_entries is unlimited or the TTL cleanup ticker is off.
const exactSweepInterval = 256

// sweepExpiredExactLocked deletes every expired exact entry. Caller must hold
// the write lock.
func (c *InMemoryCache) sweepExpiredExactLocked(now time.Time) int {
	removed := 0
	for key, entry := range c.exactEntries {
		if !entry.expiresAt.IsZero() && now.After(entry.expiresAt) {
			delete(c.exactEntries, key)
			removed++
		}
	}
	return removed
}

// evictExactLocked makes room for one exact entry. Expired entries go first;
// only when none has expired does a live entry make way. Caller must hold the
// write lock.
func (c *InMemoryCache) evictExactLocked(now time.Time) {
	if c.sweepExpiredExactLocked(now) > 0 {
		return
	}
	for key := range c.exactEntries {
		delete(c.exactEntries, key)
		break
	}
}
