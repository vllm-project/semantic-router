package runtimemetrics

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type sourceFunc func(context.Context) (Snapshot, error)

func (f sourceFunc) Snapshot(ctx context.Context) (Snapshot, error) { return f(ctx) }

func TestCacheCoalescesAndExpiresWithoutServingOldHealth(t *testing.T) {
	var calls atomic.Int32
	cache := &Cache{TTL: time.Hour, Source: sourceFunc(func(ctx context.Context) (Snapshot, error) {
		calls.Add(1)
		return Snapshot{ObservedAt: time.Now(), Models: map[string]Model{"a": {HealthyReplicas: 1}}}, nil
	})}
	var wg sync.WaitGroup
	for range 30 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := cache.Snapshot(t.Context()); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("refresh stampede: %d", calls.Load())
	}
	cache.mu.Lock()
	cache.next = time.Time{}
	cache.mu.Unlock()
	cache.Source = sourceFunc(func(context.Context) (Snapshot, error) { return Snapshot{}, fmt.Errorf("offline") })
	if _, err := cache.Snapshot(t.Context()); err == nil {
		t.Fatal("old health reused after failed refresh")
	}
}

func TestCacheWaitingCallerCanCancel(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	cache := &Cache{TTL: time.Hour, Source: sourceFunc(func(context.Context) (Snapshot, error) {
		close(entered)
		<-release
		return Snapshot{ObservedAt: time.Now()}, nil
	})}
	done := make(chan struct{})
	go func() { defer close(done); _, _ = cache.Snapshot(context.Background()) }()
	<-entered
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := cache.Snapshot(ctx); err == nil {
		t.Fatal("cancellation ignored")
	}
	close(release)
	<-done
}

func TestRegistryRejectsUnregisteredAdapter(t *testing.T) {
	var registry Registry
	if _, err := registry.Source(Options{Type: "absent", Endpoint: "http://example.test"}).Snapshot(t.Context()); err == nil {
		t.Fatal("unregistered adapter produced an observation")
	}
}
