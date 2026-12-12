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
	if _, replacing := c.exactEntries[key]; !replacing &&
		c.maxEntries > 0 && len(c.exactEntries) >= c.maxEntries {
		c.evictExactLocked(time.Now())
	}
	c.exactEntries[key] = entry
	c.scheduleExactSweepLocked(entry.expiresAt)
	return nil
}

// scheduleExactSweepLocked makes sure a sweep runs once an entry expiring at
// expiresAt has expired, so expired entries are reclaimed without a lookup or
// further writes. c.exactNextExpiry is the earliest expiry a sweep has not yet
// handled. Caller must hold the write lock.
func (c *InMemoryCache) scheduleExactSweepLocked(expiresAt time.Time) {
	if expiresAt.IsZero() || c.exactClosed {
		return
	}
	if !c.exactNextExpiry.IsZero() && !expiresAt.Before(c.exactNextExpiry) {
		return
	}
	c.exactNextExpiry = expiresAt
	// A sweep deletes an entry once now is after its expiry; the extra
	// millisecond keeps the timer from firing at the boundary.
	delay := time.Until(expiresAt) + time.Millisecond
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
	c.sweepExpiredExactLocked(time.Now())
}

// sweepExpiredExactLocked deletes every expired exact entry and schedules the
// next sweep at the earliest remaining expiry. Caller must hold the write
// lock.
func (c *InMemoryCache) sweepExpiredExactLocked(now time.Time) int {
	removed := 0
	var next time.Time
	for key, entry := range c.exactEntries {
		if entry.expiresAt.IsZero() {
			continue
		}
		if now.After(entry.expiresAt) {
			delete(c.exactEntries, key)
			removed++
			continue
		}
		if next.IsZero() || entry.expiresAt.Before(next) {
			next = entry.expiresAt
		}
	}
	c.exactNextExpiry = time.Time{}
	c.scheduleExactSweepLocked(next)
	return removed
}

// evictExactLocked makes room for one exact entry. Expired entries go first;
// only when none has expired does a live entry make way. The full sweep runs
// only once the earliest tracked expiry has passed, so inserts into a full
// tier of live entries do not scan it. Caller must hold the write lock.
func (c *InMemoryCache) evictExactLocked(now time.Time) {
	if !c.exactNextExpiry.IsZero() && now.After(c.exactNextExpiry) &&
		c.sweepExpiredExactLocked(now) > 0 {
		return
	}
	for key := range c.exactEntries {
		delete(c.exactEntries, key)
		break
	}
}
