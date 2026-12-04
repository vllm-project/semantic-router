// Package runtimemetrics translates backend fleet observations into model-level
// facts. Selection policies depend on Source, never on a backend's wire format.
package runtimemetrics

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// Model describes regular replicas of one exact served model. Inflight is the
// fleet total; Load is inflight per healthy replica, so adding replicas does
// not make a model appear more expensive to serve. Neither is token pricing.
type Model struct {
	HealthyReplicas int
	Inflight        int
	Load            float64
}

// Snapshot is immutable after publication. ObservedAt is the start of the
// observation, not the time it entered a cache. Missing models are unavailable.
type Snapshot struct {
	ObservedAt time.Time
	Models     map[string]Model
	Scheduling map[string]Scheduling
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
