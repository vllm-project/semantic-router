// Package runtimemetrics defines backend-neutral fleet observations. Selection
// policies depend on Source and Model, never on a backend's wire format.
// Backend adapters live in subpackages and register themselves by name.
package runtimemetrics

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// Model describes one exact served model. HealthyReplicas, Inflight and Load
// describe regular replicas. HealthyPool records a complete healthy serving
// pool whose load cannot be represented as regular replicas, such as one
// healthy Prefill and one healthy Decode worker. Neither is token pricing.
type Model struct {
	HealthyReplicas int
	Inflight        int
	Load            float64
	HealthyPool     bool
	Pressure        Pressure
}

// Pressure is optional capacity evidence for one model's pool. A nil field
// means no fresh, supported observation exists; it is never a measured zero.
// Rank values are reduced to the worst rank and never summed, because ranks
// are not independent replicas and their capacities are not additive.
type Pressure struct {
	// KVUsage is the highest KV cache usage ratio (0..1) among fresh ranks.
	KVUsage *float64
	// HeadroomTokens is the smallest estimated token headroom among fresh ranks.
	HeadroomTokens *uint64
	// QueuedRequests is the deepest per-rank queue (router plus backend).
	QueuedRequests *uint64
	// CachedPromptRatio is a sample-weighted pool-wide mean. It describes the
	// pool, not the affinity of any one request, and needs enough samples.
	CachedPromptRatio *float64
}

// Snapshot is immutable after publication. ObservedAt is the start of the
// observation, not the time it entered a cache. Missing models are unavailable.
type Snapshot struct {
	ObservedAt time.Time
	Models     map[string]Model
	Scheduling map[string]Scheduling
	Evidence   *ExecutionEvidence
}

type Source interface {
	Snapshot(context.Context) (Snapshot, error)
}

// Cache coalesces refreshes without a background goroutine. Waiting callers can
// cancel independently. A failed refresh is cached briefly but never republishes
// an old observation as fresh or treats missing data as zero load.
type Cache struct {
	Source  Source
	TTL     time.Duration
	mu      sync.Mutex
	next    time.Time
	value   Snapshot
	err     error
	pending chan struct{}
}

func (c *Cache) Snapshot(ctx context.Context) (Snapshot, error) {
	for {
		if err := ctx.Err(); err != nil {
			return Snapshot{}, err
		}
		c.mu.Lock()
		if time.Now().Before(c.next) {
			value, err := c.value, c.err
			c.mu.Unlock()
			return value, err
		}
		if pending := c.pending; pending != nil {
			c.mu.Unlock()
			select {
			case <-ctx.Done():
				return Snapshot{}, ctx.Err()
			case <-pending:
				continue
			}
		}
		pending := make(chan struct{})
		c.pending = pending
		c.mu.Unlock()
		value, err := c.Source.Snapshot(ctx)
		if err == nil && (value.ObservedAt.IsZero() || time.Since(value.ObservedAt) > c.TTL) {
			err = fmt.Errorf("runtime metrics observation expired during refresh")
		}
		c.mu.Lock()
		c.value, c.err = value, err
		c.next = time.Now().Add(c.TTL)
		if err == nil {
			c.next = value.ObservedAt.Add(c.TTL)
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			c.next = time.Time{} // one caller's cancellation must not poison peers
		}
		c.pending = nil
		close(pending)
		c.mu.Unlock()
		return value, err
	}
}
