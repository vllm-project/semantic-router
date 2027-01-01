package sessiontelemetry

import (
	"context"
	"fmt"
	"math"
	"sync"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
)

func TestExperienceShareMultiReplicaMergeNoDoubleCount(t *testing.T) {
	server := miniredis.RunT(t)
	cfg := RedisRouterSessionStoreConfig{
		Address:   server.Addr(),
		Timeout:   time.Second,
		TTL:       2 * time.Hour,
		KeyPrefix: "vsr:test:",
	}

	storeA, err := NewRedisRouterExperienceStore(cfg)
	if err != nil {
		t.Fatalf("NewRedisRouterExperienceStore(A): %v", err)
	}
	defer func() { _ = storeA.Close() }()

	storeB, err := NewRedisRouterExperienceStore(cfg)
	if err != nil {
		t.Fatalf("NewRedisRouterExperienceStore(B): %v", err)
	}
	defer func() { _ = storeB.Close() }()

	baseTime := time.Date(2026, 12, 17, 12, 0, 0, 0, time.UTC)

	batchA := RouterExperienceBatch{
		ReplicaID: "replica-a",
		Seq:       1,
		Model:     "model-a",
		Revision:  "rev-1",
		DecayedAt: baseTime,
		Entries: []RouterExperienceEntryState{
			{
				Decision:     "route_code",
				Tier:         1,
				Model:        "model-a",
				GoodFit:      3,
				Underpowered: 1,
				LatencyEWMA:  0.4,
				DecayedAt:    baseTime,
				LastUpdated:  baseTime,
			},
		},
	}
	if _, err = storeA.MergeBatch(context.Background(), batchA); err != nil {
		t.Fatalf("MergeBatch(A seq=1): %v", err)
	}

	if hashTTL := server.TTL("vsr:test:experience:v1:state"); hashTTL <= 0 {
		t.Fatalf("expected positive hash TTL after MergeBatch, got %v", hashTTL)
	}

	// Simulate lost reply on replica-a: resend exact same (replica-a, seq=1).
	retried, err := storeA.MergeBatch(context.Background(), batchA)
	if err != nil {
		t.Fatalf("MergeBatch(A retry seq=1): %v", err)
	}
	key := ExperienceEntryMapKey("route_code", 1, "model-a")
	if got := retried.Entries[key].GoodFit; math.Abs(got-3.0) > 1e-9 {
		t.Fatalf("retry double-counted GoodFit: got %v, want 3.0", got)
	}

	// Replica B merges its own batch 72h later (one half-life).
	laterTime := baseTime.Add(72 * time.Hour)
	batchB := RouterExperienceBatch{
		ReplicaID: "replica-b",
		Seq:       1,
		Model:     "model-a",
		Revision:  "rev-1",
		DecayedAt: laterTime,
		Entries: []RouterExperienceEntryState{
			{
				Decision:    "route_code",
				Tier:        1,
				Model:       "model-a",
				GoodFit:     2,
				Failed:      1,
				LatencyEWMA: 0.8,
				DecayedAt:   laterTime,
				LastUpdated: laterTime,
			},
		},
	}
	merged, err := storeB.MergeBatch(context.Background(), batchB)
	if err != nil {
		t.Fatalf("MergeBatch(B seq=1): %v", err)
	}
	// A's 3.0 GoodFit decayed over 72h => 1.5, plus B's 2.0 => 3.5.
	entry := merged.Entries[key]
	if math.Abs(entry.GoodFit-3.5) > 1e-6 {
		t.Fatalf("merged GoodFit = %v, want 3.5", entry.GoodFit)
	}
	if math.Abs(entry.Underpowered-0.5) > 1e-6 {
		t.Fatalf("merged Underpowered = %v, want 0.5", entry.Underpowered)
	}
	if math.Abs(entry.Failed-1.0) > 1e-6 {
		t.Fatalf("merged Failed = %v, want 1.0", entry.Failed)
	}
	// Weighted EWMA: A decayed weight = 2.0 (1.5+0.5) at 0.4, B weight = 3.0 (2.0+1.0) at 0.8 => 0.64.
	if math.Abs(entry.LatencyEWMA-0.64) > 1e-6 {
		t.Fatalf("merged LatencyEWMA = %v, want 0.64", entry.LatencyEWMA)
	}

	// Prune check: insert > 256 ephemeral replicas and ensure ReplicaSeqs stays bounded.
	for i := 0; i < 270; i++ {
		_, err = storeA.MergeBatch(context.Background(), RouterExperienceBatch{
			ReplicaID: fmt.Sprintf("ephemeral-pod-%03d", i),
			Seq:       1,
			Model:     "model-a",
			Revision:  "rev-1",
			DecayedAt: laterTime,
			Entries:   []RouterExperienceEntryState{},
		})
		if err != nil {
			t.Fatalf("MergeBatch ephemeral %d: %v", i, err)
		}
	}

	fleet, err := storeB.PullAll(context.Background())
	if err != nil {
		t.Fatalf("PullAll: %v", err)
	}
	if len(fleet.Models) != 1 {
		t.Fatalf("expected 1 model state, got %d", len(fleet.Models))
	}
	if got := len(fleet.Models[0].ReplicaSeqs); got > redisExperienceMaxReplicas {
		t.Fatalf("ReplicaSeqs grew beyond bound %d: got %d", redisExperienceMaxReplicas, got)
	}
}

func TestExperienceStoreRevisionIsolationAndConcurrentMerge(t *testing.T) {
	server := miniredis.RunT(t)
	cfg := RedisRouterSessionStoreConfig{
		Address: server.Addr(),
		Timeout: time.Second,
	}

	store, err := NewRedisRouterExperienceStore(cfg)
	if err != nil {
		t.Fatalf("NewRedisRouterExperienceStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	now := time.Date(2026, 12, 30, 12, 0, 0, 0, time.UTC)

	// Two revisions of the same model stay isolated in distinct Hash fields.
	if _, err = store.MergeBatch(context.Background(), RouterExperienceBatch{
		ReplicaID: "r1",
		Seq:       1,
		Model:     "qwen-72b",
		Revision:  "rev-1",
		DecayedAt: now,
		Entries: []RouterExperienceEntryState{
			{Decision: "code", Tier: 1, Model: "qwen-72b", GoodFit: 4, DecayedAt: now, LastUpdated: now},
		},
	}); err != nil {
		t.Fatalf("MergeBatch rev-1: %v", err)
	}
	if _, err = store.MergeBatch(context.Background(), RouterExperienceBatch{
		ReplicaID: "r1",
		Seq:       1,
		Model:     "qwen-72b",
		Revision:  "rev-2",
		DecayedAt: now,
		Entries: []RouterExperienceEntryState{
			{Decision: "code", Tier: 1, Model: "qwen-72b", Failed: 2, DecayedAt: now, LastUpdated: now},
		},
	}); err != nil {
		t.Fatalf("MergeBatch rev-2: %v", err)
	}

	// Concurrent merges from multiple replicas into rev-2 must not lose updates.
	const workers = 4
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for i := range workers {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, mErr := store.MergeBatch(context.Background(), RouterExperienceBatch{
				ReplicaID: fmt.Sprintf("concurrent-%d", idx),
				Seq:       1,
				Model:     "qwen-72b",
				Revision:  "rev-2",
				DecayedAt: now,
				Entries: []RouterExperienceEntryState{
					{Decision: "code", Tier: 1, Model: "qwen-72b", GoodFit: 1, DecayedAt: now, LastUpdated: now},
				},
			})
			if mErr != nil {
				errCh <- mErr
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for mErr := range errCh {
		t.Fatalf("concurrent MergeBatch failed: %v", mErr)
	}

	fleet, err := store.PullAll(context.Background())
	if err != nil {
		t.Fatalf("PullAll: %v", err)
	}
	if len(fleet.Models) != 2 {
		t.Fatalf("expected 2 isolated revisions, got %d", len(fleet.Models))
	}

	key := ExperienceEntryMapKey("code", 1, "qwen-72b")
	byRev := make(map[string]RouterExperienceModelState, len(fleet.Models))
	for _, m := range fleet.Models {
		byRev[m.Revision] = m
	}
	if got := byRev["rev-1"].Entries[key].GoodFit; math.Abs(got-4.0) > 1e-9 {
		t.Fatalf("rev-1 GoodFit = %v, want 4.0", got)
	}
	if got := byRev["rev-1"].Entries[key].Failed; got != 0 {
		t.Fatalf("rev-1 leaked rev-2 Failed = %v", got)
	}
	if got := byRev["rev-2"].Entries[key].GoodFit; math.Abs(got-float64(workers)) > 1e-9 {
		t.Fatalf("rev-2 concurrent GoodFit = %v, want %d", got, workers)
	}
	if got := byRev["rev-2"].Entries[key].Failed; math.Abs(got-2.0) > 1e-9 {
		t.Fatalf("rev-2 Failed = %v, want 2.0", got)
	}
}

func TestExperienceStoreValidationAndUnavailableErrors(t *testing.T) {
	if _, err := NewRedisRouterExperienceStore(RedisRouterSessionStoreConfig{}); err == nil {
		t.Fatal("expected error for empty address")
	}
	if _, err := NewRedisRouterExperienceStoreWithClient(nil, RedisRouterSessionStoreConfig{}); err == nil {
		t.Fatal("expected error for nil client")
	}

	server := miniredis.RunT(t)
	addr := server.Addr()
	store, err := NewRedisRouterExperienceStore(RedisRouterSessionStoreConfig{
		Address: addr,
		Timeout: 100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewRedisRouterExperienceStore: %v", err)
	}
	defer func() { _ = store.Close() }()

	if _, err = store.MergeBatch(context.Background(), RouterExperienceBatch{}); err == nil {
		t.Fatal("expected error for empty model in MergeBatch")
	}
	if _, err = store.MergeBatch(context.Background(), RouterExperienceBatch{
		ReplicaID: "r1",
		Seq:       0,
		Model:     "model-a",
	}); err == nil {
		t.Fatal("expected error for seq=0 with non-empty replica_id")
	}

	// Empty store returns empty fleet snapshot without error.
	empty, err := store.PullAll(context.Background())
	if err != nil || len(empty.Models) != 0 {
		t.Fatalf("PullAll on empty store = (%+v, %v), want empty slice and nil err", empty, err)
	}

	// Shutting down Redis makes MergeBatch and PullAll return errors promptly.
	server.Close()
	if _, err = store.MergeBatch(context.Background(), RouterExperienceBatch{
		ReplicaID: "r1",
		Seq:       1,
		Model:     "model-a",
	}); err == nil {
		t.Fatal("expected MergeBatch error when Redis is away")
	}
	if _, err = store.PullAll(context.Background()); err == nil {
		t.Fatal("expected PullAll error when Redis is away")
	}
}

func TestExperienceStoreZeroCacheHitObservedVsUnobserved(t *testing.T) {
	now := time.Date(2027, 1, 1, 12, 0, 0, 0, time.UTC)
	key := ExperienceEntryMapKey("code", 1, "model-a")

	batches := map[string]RouterExperienceBatch{
		"A": {
			ReplicaID: "replica-a",
			Seq:       1,
			Model:     "model-a",
			Revision:  "rev-1",
			DecayedAt: now,
			Entries: []RouterExperienceEntryState{
				{
					Decision:         "code",
					Tier:             1,
					Model:            "model-a",
					CacheHitEWMA:     0.8,
					CacheObserved:    true,
					TelemetrySamples: 1,
					DecayedAt:        now,
					LastUpdated:      now,
				},
			},
		},
		"B": {
			ReplicaID: "replica-b",
			Seq:       1,
			Model:     "model-a",
			Revision:  "rev-1",
			DecayedAt: now,
			Entries: []RouterExperienceEntryState{
				{
					Decision:         "code",
					Tier:             1,
					Model:            "model-a",
					CacheHitEWMA:     0.0,
					CacheObserved:    true,
					TelemetrySamples: 1,
					DecayedAt:        now,
					LastUpdated:      now,
				},
			},
		},
		"C": {
			ReplicaID: "replica-c",
			Seq:       1,
			Model:     "model-a",
			Revision:  "rev-1",
			DecayedAt: now,
			Entries: []RouterExperienceEntryState{
				{
					Decision:    "code",
					Tier:        1,
					Model:       "model-a",
					GoodFit:     2,
					DecayedAt:   now,
					LastUpdated: now,
				},
			},
		},
	}

	permutations := [][]string{
		{"A", "B", "C"},
		{"A", "C", "B"},
		{"B", "A", "C"},
		{"B", "C", "A"},
		{"C", "A", "B"},
		{"C", "B", "A"},
	}

	for _, order := range permutations {
		name := order[0] + order[1] + order[2]
		t.Run(name, func(t *testing.T) {
			server := miniredis.RunT(t)
			store, err := NewRedisRouterExperienceStore(RedisRouterSessionStoreConfig{
				Address: server.Addr(),
				Timeout: time.Second,
			})
			if err != nil {
				t.Fatalf("NewRedisRouterExperienceStore: %v", err)
			}
			defer func() { _ = store.Close() }()

			for _, label := range order {
				if _, err = store.MergeBatch(context.Background(), batches[label]); err != nil {
					t.Fatalf("MergeBatch(%s): %v", label, err)
				}
			}

			fleet, err := store.PullAll(context.Background())
			if err != nil {
				t.Fatalf("PullAll: %v", err)
			}
			if len(fleet.Models) != 1 {
				t.Fatalf("expected 1 model state, got %d", len(fleet.Models))
			}
			entry := fleet.Models[0].Entries[key]
			if !entry.CacheObserved {
				t.Fatal("expected CacheObserved to be true")
			}
			if math.Abs(entry.CacheHitEWMA-0.4) > 1e-6 {
				t.Fatalf("order %s: CacheHitEWMA = %v, want 0.4", name, entry.CacheHitEWMA)
			}
			if math.Abs(entry.CacheWeight-2.0) > 1e-6 {
				t.Fatalf("order %s: CacheWeight = %v, want 2.0", name, entry.CacheWeight)
			}
			if math.Abs(entry.GoodFit-2.0) > 1e-6 {
				t.Fatalf("order %s: GoodFit = %v, want 2.0", name, entry.GoodFit)
			}
			if math.Abs(entry.TelemetrySamples-2.0) > 1e-6 {
				t.Fatalf("order %s: TelemetrySamples = %v, want 2.0", name, entry.TelemetrySamples)
			}
			if entry.LatencyObserved || entry.LatencyWeight != 0 {
				t.Fatalf("order %s: unexpected Latency observation: observed=%v weight=%v", name, entry.LatencyObserved, entry.LatencyWeight)
			}
		})
	}
}
