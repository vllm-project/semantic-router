package looper

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/openai/openai-go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// ---- helpers ----------------------------------------------------------------

func makeTestState(id string) *workflowPendingToolState {
	return &workflowPendingToolState{
		ID:         id,
		CreatedAt:  time.Now().UTC(),
		RecipeName: string(config.DefaultRecipeName),
	}
}

func consumeWorkflowState(s workflowToolStateStore, id string) (*workflowPendingToolState, bool, error) {
	return consumeWorkflowStateForRecipe(s, config.DefaultRecipeName, id)
}

func consumeWorkflowStateForRecipe(s workflowToolStateStore, recipe config.RecipeName, id string) (*workflowPendingToolState, bool, error) {
	ctx := context.Background()
	claim, ok, err := s.Claim(ctx, recipe, id)
	if err != nil || !ok {
		return nil, ok, err
	}
	if err := s.Commit(ctx, recipe, id, claim.Token); err != nil {
		return nil, false, err
	}
	return claim.State, true, nil
}

func setWorkflowStateClaimLease(t *testing.T, d time.Duration) {
	t.Helper()
	workflowStateClaimLeaseMu.Lock()
	prev := workflowStateClaimLease
	workflowStateClaimLease = d
	workflowStateClaimLeaseMu.Unlock()
	t.Cleanup(func() {
		workflowStateClaimLeaseMu.Lock()
		workflowStateClaimLease = prev
		workflowStateClaimLeaseMu.Unlock()
	})
}

// workflowStateManualClock is a store time source that only moves when a test
// advances it, so lease assertions do not depend on scheduling.
type workflowStateManualClock struct {
	mu  sync.Mutex
	now time.Time
}

func newWorkflowStateManualClock() *workflowStateManualClock {
	return &workflowStateManualClock{now: time.Now().UTC()}
}

func (c *workflowStateManualClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *workflowStateManualClock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
}

// useWorkflowStateClock points a memory or file store at clock. Redis leases
// live in the server, so Redis tests advance miniredis instead.
func useWorkflowStateClock(t *testing.T, s workflowToolStateStore, clock *workflowStateManualClock) {
	t.Helper()
	switch store := s.(type) {
	case *workflowMemoryToolStateStore:
		store.mu.Lock()
		store.now = clock.Now
		store.mu.Unlock()
	case *workflowFileToolStateStore:
		store.mu.Lock()
		store.now = clock.Now
		store.mu.Unlock()
	default:
		t.Fatalf("%T has no injectable clock", s)
	}
}

func makeOversizedState() *workflowPendingToolState {
	// Build a state whose JSON serialisation exceeds maxStatePayloadBytes.
	big := make([]byte, maxStatePayloadBytes+1)
	for i := range big {
		big[i] = 'x'
	}
	return &workflowPendingToolState{
		ID:           "oversized",
		CreatedAt:    time.Now().UTC(),
		AssistantRaw: big,
	}
}

// backends returns the three backend constructors for table-driven tests.
// Each entry yields a fresh, ready-to-use store and a cleanup function.
func backends(t *testing.T) []struct {
	name  string
	store func() workflowToolStateStore
} {
	t.Helper()
	return []struct {
		name  string
		store func() workflowToolStateStore
	}{
		{
			name: "memory",
			store: func() workflowToolStateStore {
				return newWorkflowMemoryToolStateStore(30 * time.Minute)
			},
		},
		{
			name: "file",
			store: func() workflowToolStateStore {
				dir := filepath.Join(t.TempDir(), "state")
				return newWorkflowFileToolStateStore(dir, 30*time.Minute)
			},
		},
		// Redis is excluded from unit tests because it requires an
		// external server. The Redis backend shares the same interface
		// contract; integration tests cover it via the E2E harness.
	}
}

// ---- Pause / Resume (two-request conformance) -------------------------------

func TestStateStore_PauseResume(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			// Request 1: pause — put state.
			state := makeTestState("resume-test")
			id, err := s.Put(ctx, state)
			if err != nil {
				t.Fatalf("Put: %v", err)
			}

			// Request 2: resume — take state by ID from a fresh context.
			got, ok, err := consumeWorkflowState(s, id)
			if err != nil {
				t.Fatalf("Take: %v", err)
			}
			if !ok {
				t.Fatal("Take returned ok=false; expected to find the paused state")
			}
			if got.ID != state.ID {
				t.Fatalf("Take ID = %q, want %q", got.ID, state.ID)
			}

			// Second take must return nothing (already consumed).
			_, ok2, err := consumeWorkflowState(s, id)
			if err != nil {
				t.Fatalf("second Take: %v", err)
			}
			if ok2 {
				t.Fatal("second Take returned ok=true; state should have been consumed")
			}
		})
	}
}

// ---- Concurrent Take (exactly-once) -----------------------------------------

func TestStateStore_TakeMissing(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()

			got, ok, err := consumeWorkflowState(s, "nonexistent-id")
			if err != nil {
				t.Fatalf("Take error: %v", err)
			}
			if ok || got != nil {
				t.Fatal("Take returned state for nonexistent ID")
			}
		})
	}
}

func TestStateStore_Clear(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			state1 := makeTestState("clear-1")
			state2 := makeTestState("clear-2")

			if _, err := s.Put(ctx, state1); err != nil {
				t.Fatalf("Put: %v", err)
			}
			if _, err := s.Put(ctx, state2); err != nil {
				t.Fatalf("Put: %v", err)
			}

			if err := s.Clear(ctx); err != nil {
				t.Fatalf("Clear: %v", err)
			}

			_, ok1, _ := consumeWorkflowState(s, state1.ID)
			_, ok2, _ := consumeWorkflowState(s, state2.ID)
			if ok1 || ok2 {
				t.Fatal("Clear failed to remove state")
			}
		})
	}
}

// ---- Concurrent Take (exactly-once) -----------------------------------------

func TestStateStore_ConcurrentTakeExactlyOnce(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			state := makeTestState("race-test")
			_, err := s.Put(ctx, state)
			if err != nil {
				t.Fatalf("Put: %v", err)
			}

			const goroutines = 20
			var won int64
			var wg sync.WaitGroup
			wg.Add(goroutines)

			for i := 0; i < goroutines; i++ {
				go func() {
					defer wg.Done()
					_, ok, takeErr := consumeWorkflowState(s, "race-test")
					if takeErr != nil {
						t.Errorf("Take: %v", takeErr)
						return
					}
					if ok {
						atomic.AddInt64(&won, 1)
					}
				}()
			}
			wg.Wait()

			if won != 1 {
				t.Fatalf("concurrent Take: %d goroutines got the state, want exactly 1", won)
			}
		})
	}
}

// ---- Payload size cap -------------------------------------------------------

func TestStateStore_PayloadSizeCap(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			_, err := s.Put(ctx, makeOversizedState())
			if err == nil {
				t.Fatal("Put should reject oversized payload")
			}
			if !strings.Contains(err.Error(), "exceeds limit") {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

// ---- Memory cardinality cap -------------------------------------------------

func TestMemoryStateStore_CardinalityCap(t *testing.T) {
	s := newWorkflowMemoryToolStateStore(30 * time.Minute)
	defer s.Close()
	ctx := context.Background()

	// Fill to capacity.
	for i := 0; i < maxMemoryStateEntries; i++ {
		state := &workflowPendingToolState{CreatedAt: time.Now().UTC()}
		if _, err := s.Put(ctx, state); err != nil {
			t.Fatalf("Put[%d]: %v", i, err)
		}
	}

	// One more should fail.
	state := &workflowPendingToolState{CreatedAt: time.Now().UTC()}
	_, err := s.Put(ctx, state)
	if err == nil {
		t.Fatal("Put should reject when at cardinality cap")
	}
	if !strings.Contains(err.Error(), "capacity") {
		t.Fatalf("unexpected error: %v", err)
	}

	// Replacing an existing entry should still succeed at capacity.
	existingID := ""
	for _, entry := range s.states {
		if entry.state != nil {
			existingID = entry.state.ID
			break
		}
	}
	if existingID == "" {
		t.Fatal("expected at least one stored state")
	}
	replacement := &workflowPendingToolState{ID: existingID, CreatedAt: time.Now().UTC()}
	if _, err := s.Put(ctx, replacement); err != nil {
		t.Fatalf("Put replacement at capacity: %v", err)
	}
}

// ---- Memory aggregate byte cap ----------------------------------------------

func TestMemoryStateStore_AggregateByteCap(t *testing.T) {
	s := newWorkflowMemoryToolStateStore(30 * time.Minute)
	defer s.Close()
	ctx := context.Background()

	// Fill to just under capacity.
	// We'll generate a payload that fits easily under the single-item payload limit (maxStatePayloadBytes).
	chunkSize := maxStatePayloadBytes / 4
	large := make([]byte, chunkSize)
	for i := range large {
		large[i] = 'y'
	}

	// Keep putting until we hit the capacity error.
	var hitCap bool
	for i := 0; i < 1000; i++ {
		state := &workflowPendingToolState{ID: fmt.Sprintf("big-%d", i), CreatedAt: time.Now().UTC(), AssistantRaw: large}
		if _, err := s.Put(ctx, state); err != nil {
			if strings.Contains(err.Error(), "max 104857600") { // 100 MiB
				hitCap = true
				break
			}
			t.Fatalf("Put[%d] unexpected error: %v", i, err)
		}
	}
	if !hitCap {
		t.Fatal("Put should reject when at aggregate byte cap")
	}
}

// ---- TTL expiry -------------------------------------------------------------

func TestStateStore_TTLExpiry(t *testing.T) {
	// Use a very short TTL so expiry happens inside the test.
	for _, backend := range []struct {
		name  string
		store func() workflowToolStateStore
	}{
		{
			name: "memory",
			store: func() workflowToolStateStore {
				return newWorkflowMemoryToolStateStore(1 * time.Millisecond)
			},
		},
		{
			name: "file",
			store: func() workflowToolStateStore {
				return newWorkflowFileToolStateStore(
					filepath.Join(t.TempDir(), "ttl"), 1*time.Millisecond,
				)
			},
		},
	} {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			state := makeTestState("ttl-test")
			_, err := s.Put(ctx, state)
			if err != nil {
				t.Fatalf("Put: %v", err)
			}

			// Wait for TTL to pass.
			time.Sleep(10 * time.Millisecond)

			_, ok, err := consumeWorkflowState(s, "ttl-test")
			if err != nil {
				t.Fatalf("Take: %v", err)
			}
			if ok {
				t.Fatal("Take returned expired state; TTL not enforced")
			}
		})
	}
}

func TestStateStore_RejectsEmptyClaimTokenOnUnclaimedState(t *testing.T) {
	for _, backend := range []struct {
		name  string
		store func() workflowToolStateStore
	}{
		{
			name: "memory",
			store: func() workflowToolStateStore {
				return newWorkflowMemoryToolStateStore(time.Minute)
			},
		},
		{
			name: "file",
			store: func() workflowToolStateStore {
				return newWorkflowFileToolStateStore(
					filepath.Join(t.TempDir(), "empty-token"), time.Minute,
				)
			},
		},
	} {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			defer s.Close()
			ctx := context.Background()

			orig := makeTestState("unclaimed-empty-token")
			orig.AssistantRaw = []byte("original")
			id, err := s.Put(ctx, orig)
			if err != nil {
				t.Fatalf("Put: %v", err)
			}

			recipe := config.RecipeName(orig.RecipeName)
			updated := makeTestState("unclaimed-empty-token")
			updated.AssistantRaw = []byte("overwritten")
			if replaceErr := s.Replace(ctx, recipe, id, "", updated); replaceErr == nil || !strings.Contains(replaceErr.Error(), "claim is not held") {
				t.Fatalf("Replace with empty token: got %v, want claim-not-held error", replaceErr)
			}
			if renewErr := s.Renew(ctx, recipe, id, ""); renewErr == nil || !strings.Contains(renewErr.Error(), "claim is not held") {
				t.Fatalf("Renew with empty token: got %v, want claim-not-held error", renewErr)
			}
			if releaseErr := s.Release(ctx, recipe, id, ""); releaseErr == nil || !strings.Contains(releaseErr.Error(), "claim is not held") {
				t.Fatalf("Release with empty token: got %v, want claim-not-held error", releaseErr)
			}

			claim, ok, err := s.Claim(ctx, recipe, id)
			if err != nil || !ok {
				t.Fatalf("Claim after rejected empty-token ops: ok=%v err=%v", ok, err)
			}
			if string(claim.State.AssistantRaw) != "original" {
				t.Fatalf("state was mutated by rejected Replace: got %q, want %q", string(claim.State.AssistantRaw), "original")
			}
		})
	}
}

// ---- Close idempotency ------------------------------------------------------

func TestStateStore_CloseIdempotent(t *testing.T) {
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			// Calling Close twice must not panic (sync.Once guard).
			if err := s.Close(); err != nil {
				t.Fatalf("first Close: %v", err)
			}
			if err := s.Close(); err != nil {
				t.Fatalf("second Close: %v", err)
			}
		})
	}
}

// ---- Redis Integration ------------------------------------------------------

func setupRedisStore(t *testing.T) (*miniredis.Miniredis, *workflowRedisToolStateStore) {
	t.Helper()
	mr, err := miniredis.Run()
	if err != nil {
		t.Fatalf("miniredis.Run: %v", err)
	}

	cfg := config.WorkflowStateRedisConfig{
		Address:   mr.Addr(),
		KeyPrefix: "test-redis:",
	}
	s := newWorkflowRedisToolStateStore(cfg, 100*time.Millisecond)
	return mr, s
}

func TestWorkflowRedisToolStateStore_PauseResume(t *testing.T) {
	mr, s := setupRedisStore(t)
	defer mr.Close()
	defer s.Close()

	ctx := context.Background()
	state := makeTestState("redis-test")
	id, putErr := s.Put(ctx, state)
	if putErr != nil {
		t.Fatalf("Put: %v", putErr)
	}

	got, ok, takeErr := consumeWorkflowState(s, id)
	if takeErr != nil {
		t.Fatalf("Take: %v", takeErr)
	}
	if !ok || got.ID != state.ID {
		t.Fatalf("Take failed. ok=%v, got=%v", ok, got)
	}
}

func TestWorkflowRedisToolStateStore_TTLExpiry(t *testing.T) {
	mr, s := setupRedisStore(t)
	defer mr.Close()
	defer s.Close()

	ctx := context.Background()
	state2 := makeTestState("redis-ttl")
	_, putErr := s.Put(ctx, state2)
	if putErr != nil {
		t.Fatalf("Put: %v", putErr)
	}
	mr.FastForward(200 * time.Millisecond) // fast-forward miniredis time
	time.Sleep(10 * time.Millisecond)      // wait for local TTL logic just in case

	_, ok, takeErr := consumeWorkflowState(s, "redis-ttl")
	if takeErr != nil {
		t.Fatalf("Take: %v", takeErr)
	}
	if ok {
		t.Fatal("Take returned expired state; TTL not enforced")
	}
}

func TestWorkflowRedisToolStateStore_ConnectionPoolStable(t *testing.T) {
	mr := miniredis.RunT(t)
	cfg := config.WorkflowStateRedisConfig{
		Address:  mr.Addr(),
		PoolSize: 2,
	}
	s := newWorkflowRedisToolStateStore(cfg, time.Hour)
	defer s.Close()

	ctx := context.Background()
	const workers = 16
	const opsPerWorker = 25

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			for i := 0; i < opsPerWorker; i++ {
				state := makeTestState(fmt.Sprintf("pool-%d-%d", workerID, i))
				id, putErr := s.Put(ctx, state)
				if putErr != nil {
					t.Errorf("Put: %v", putErr)
					return
				}
				if _, _, takeErr := consumeWorkflowState(s, id); takeErr != nil {
					t.Errorf("Take: %v", takeErr)
					return
				}
			}
		}(w)
	}
	wg.Wait()

	stats := s.client.PoolStats()
	if int(stats.TotalConns) > cfg.PoolSize {
		t.Fatalf("redis pool exceeded configured size: total=%d pool_size=%d", stats.TotalConns, cfg.PoolSize)
	}
}

func TestWorkflowRedisToolStateStore_Clear(t *testing.T) {
	mr, s := setupRedisStore(t)
	defer mr.Close()
	defer s.Close()

	ctx := context.Background()
	state3 := makeTestState("redis-clear1")
	state4 := makeTestState("redis-clear2")
	if _, putErr := s.Put(ctx, state3); putErr != nil {
		t.Fatalf("Put: %v", putErr)
	}
	if _, putErr := s.Put(ctx, state4); putErr != nil {
		t.Fatalf("Put: %v", putErr)
	}

	if clearErr := s.Clear(ctx); clearErr != nil {
		t.Fatalf("Clear: %v", clearErr)
	}

	_, ok, _ := consumeWorkflowState(s, "redis-clear1")
	if ok {
		t.Fatal("Clear failed to remove state")
	}
}

func TestFileStateStore_AggregateByteCap(t *testing.T) {
	dir := t.TempDir()
	store := newWorkflowFileToolStateStore(dir, time.Hour)
	defer store.Close()

	ctx := context.Background()
	state1 := makeTestState("file-cap-1")
	if _, err := store.Put(ctx, state1); err != nil {
		t.Fatalf("Put state1: %v", err)
	}

	store.mu.Lock()
	initialBytes := store.currentBytes
	if initialBytes <= 0 {
		store.mu.Unlock()
		t.Fatalf("expected currentBytes > 0, got %d", initialBytes)
	}
	// Simulate store being near 100 MiB limit
	store.currentBytes = maxAggregateStateBytes - 10
	store.mu.Unlock()

	state2 := makeTestState("file-cap-2")
	_, err := store.Put(ctx, state2)
	if err == nil {
		t.Fatalf("expected Put to fail when aggregate capacity exceeded, but succeeded")
	}
	if !strings.Contains(err.Error(), "capacity") {
		t.Fatalf("expected capacity error message, got: %v", err)
	}

	store.mu.Lock()
	if store.currentBytes != maxAggregateStateBytes-10 {
		store.mu.Unlock()
		t.Fatalf("expected currentBytes rolled back to %d, got %d", maxAggregateStateBytes-10, store.currentBytes)
	}
	// Reset currentBytes to actual size of state1 for clean take
	store.currentBytes = initialBytes
	store.mu.Unlock()

	taken, ok, err := consumeWorkflowState(store, "file-cap-1")
	if err != nil || !ok || taken == nil {
		t.Fatalf("Take state1 failed: ok=%v, err=%v", ok, err)
	}

	store.mu.Lock()
	if store.currentBytes != 0 {
		store.mu.Unlock()
		t.Fatalf("expected currentBytes to be 0 after taking all states, got %d", store.currentBytes)
	}
	store.mu.Unlock()
}

func assertFileStoreCurrentBytes(t *testing.T, store *workflowFileToolStateStore, want int64) {
	t.Helper()
	store.mu.Lock()
	actual := store.currentBytes
	store.mu.Unlock()
	if actual != want {
		t.Fatalf("expected currentBytes %d, got %d", want, actual)
	}
}

func assertNoWorkflowStateStoreArtifacts(t *testing.T, dir string) {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir: %v", err)
	}
	for _, e := range entries {
		name := e.Name()
		if strings.HasSuffix(name, ".json") || strings.Contains(name, ".take-") || strings.Contains(name, ".tmp-") {
			t.Fatalf("unexpected leftover file on disk: %s", name)
		}
	}
}

func fileStorePutTakeWorker(t *testing.T, store *workflowFileToolStateStore, ctx context.Context, workerID, ops int) {
	t.Helper()
	for i := 0; i < ops; i++ {
		id := fmt.Sprintf("race-state-%d-%d", workerID, i)
		st := makeTestState(id)
		if _, putErr := store.Put(ctx, st); putErr != nil {
			t.Errorf("worker %d Put failed: %v", workerID, putErr)
			return
		}
		taken, ok, takeErr := consumeWorkflowState(store, id)
		if takeErr != nil || !ok || taken == nil {
			t.Errorf("worker %d Take failed: ok=%v, err=%v", workerID, ok, takeErr)
			return
		}
	}
}

func writeWorkflowStateJSONFile(t *testing.T, dir, name string, state *workflowPendingToolState) []byte {
	t.Helper()
	data, err := json.Marshal(state)
	if err != nil {
		t.Fatalf("marshal %s: %v", name, err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
	return data
}

func writeStartupOrphanArtifacts(t *testing.T, dir, namespacedJSON string) {
	t.Helper()
	for _, name := range []string{namespacedJSON + ".take-orphan", "startup-3.json.tmp-orphan"} {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte("orphan"), 0o600); err != nil {
			t.Fatalf("write orphan %s: %v", path, err)
		}
	}
}

func workflowStateFileName(t *testing.T, recipe config.RecipeName, id string) string {
	t.Helper()
	namespaced, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		t.Fatalf("namespace %s: %v", id, err)
	}
	return workflowStateStoreFileName(namespaced)
}

func assertPathNotExist(t *testing.T, path string) {
	t.Helper()
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatalf("expected %s to be removed, stat err=%v", path, err)
	}
}

func requireWorkflowStateTake(t *testing.T, store *workflowFileToolStateStore, ctx context.Context, id string) {
	t.Helper()
	taken, ok, err := consumeWorkflowState(store, id)
	if err != nil || !ok || taken == nil {
		t.Fatalf("Take %s failed: ok=%v err=%v", id, ok, err)
	}
}

func TestFileStateStore_ReclamationAndRaceSafety(t *testing.T) {
	dir := t.TempDir()
	store := newWorkflowFileToolStateStore(dir, time.Hour)
	defer store.Close()

	ctx := context.Background()
	const workers = 8
	const opsPerWorker = 20

	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(workerID int) {
			defer wg.Done()
			fileStorePutTakeWorker(t, store, ctx, workerID, opsPerWorker)
		}(w)
	}
	wg.Wait()

	assertFileStoreCurrentBytes(t, store, 0)
	assertNoWorkflowStateStoreArtifacts(t, dir)
}

func TestFileStateStore_StartupRecovery(t *testing.T) {
	dir := t.TempDir()
	name1 := workflowStateFileName(t, config.DefaultRecipeName, "startup-1")
	name2 := workflowStateFileName(t, config.DefaultRecipeName, "startup-2")
	d1 := writeWorkflowStateJSONFile(t, dir, name1, makeTestState("startup-1"))
	d2 := writeWorkflowStateJSONFile(t, dir, name2, makeTestState("startup-2"))
	writeStartupOrphanArtifacts(t, dir, name1)

	store := newWorkflowFileToolStateStore(dir, time.Hour)
	defer store.Close()

	assertFileStoreCurrentBytes(t, store, int64(len(d1)+len(d2)))
	assertPathNotExist(t, filepath.Join(dir, name1+".take-orphan"))
	assertPathNotExist(t, filepath.Join(dir, "startup-3.json.tmp-orphan"))

	ctx := context.Background()
	requireWorkflowStateTake(t, store, ctx, "startup-1")
	requireWorkflowStateTake(t, store, ctx, "startup-2")
	assertFileStoreCurrentBytes(t, store, 0)
}

func TestStateStore_RecipeNamespaceIsolation(t *testing.T) {
	t.Parallel()
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "shared-decision-state"
			state := makeTestState(id)
			state.RecipeName = "recipe-a"
			state.DecisionName = "shared-decision"
			if _, err := s.Put(ctx, state); err != nil {
				t.Fatalf("Put: %v", err)
			}

			got, ok, err := consumeWorkflowStateForRecipe(s, "recipe-b", id)
			if err != nil {
				t.Fatalf("cross-recipe Claim: %v", err)
			}
			if ok || got != nil {
				t.Fatal("recipe B consumed recipe A's namespaced state")
			}

			got, ok, err = consumeWorkflowStateForRecipe(s, "recipe-a", id)
			if err != nil || !ok || got == nil {
				t.Fatalf("recipe A Claim failed: ok=%v err=%v", ok, err)
			}
			if got.RecipeName != "recipe-a" {
				t.Fatalf("stored recipe = %q, want recipe-a", got.RecipeName)
			}
		})
	}
}

func TestStateStore_RejectsUnscopedLegacyState(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	const id = "legacy-unscoped"

	t.Run("memory", func(t *testing.T) {
		s := newWorkflowMemoryToolStateStore(time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		s.mu.Lock()
		s.states[id] = memoryStateEntry{state: &workflowPendingToolState{ID: id, CreatedAt: time.Now().UTC()}}
		s.mu.Unlock()
		_, _, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if !errors.Is(err, errWorkflowStateUnscoped) {
			t.Fatalf("Claim unscoped memory = %v, want %v", err, errWorkflowStateUnscoped)
		}
	})

	t.Run("file", func(t *testing.T) {
		dir := t.TempDir()
		s := newWorkflowFileToolStateStore(dir, time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		writeWorkflowStateJSONFile(t, dir, id+".json", &workflowPendingToolState{ID: id, CreatedAt: time.Now().UTC()})
		_, _, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if !errors.Is(err, errWorkflowStateUnscoped) {
			t.Fatalf("Claim unscoped file = %v, want %v", err, errWorkflowStateUnscoped)
		}
	})

	t.Run("redis", func(t *testing.T) {
		mr, s := setupRedisStore(t)
		t.Cleanup(func() {
			_ = s.Close()
			mr.Close()
		})
		legacy, err := json.Marshal(&workflowPendingToolState{ID: id, CreatedAt: time.Now().UTC()})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		if setErr := s.client.Set(ctx, s.legacyKey(id), legacy, time.Hour).Err(); setErr != nil {
			t.Fatalf("SET legacy: %v", setErr)
		}
		_, _, err = s.Claim(ctx, config.DefaultRecipeName, id)
		if !errors.Is(err, errWorkflowStateUnscoped) {
			t.Fatalf("Claim unscoped redis = %v, want %v", err, errWorkflowStateUnscoped)
		}
	})
}

func TestStateStore_ClaimLeaseBusyThenRecover(t *testing.T) {
	setWorkflowStateClaimLease(t, 80*time.Millisecond)
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			assertClaimLeaseBusyThenRecover(t, s, func() {
				time.Sleep(120 * time.Millisecond)
			})
		})
	}
	t.Run("redis", func(t *testing.T) {
		mr := miniredis.RunT(t)
		s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
			Address:   mr.Addr(),
			KeyPrefix: "test-lease:",
		}, time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		assertClaimLeaseBusyThenRecover(t, s, func() {
			mr.FastForward(120 * time.Millisecond)
		})
	})
}

func TestWorkflowRedisToolStateStore_CommitAfterLeaseExpiryDeletesState(t *testing.T) {
	setWorkflowStateClaimLease(t, 80*time.Millisecond)
	mr := miniredis.RunT(t)
	s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
		Address:   mr.Addr(),
		KeyPrefix: "test-commit-expiry:",
	}, time.Hour)
	t.Cleanup(func() { _ = s.Close() })

	ctx := context.Background()
	const id = "commit-after-expiry"
	if _, err := s.Put(ctx, makeTestState(id)); err != nil {
		t.Fatalf("Put: %v", err)
	}
	claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || claim == nil {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	mr.FastForward(120 * time.Millisecond)
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, claim.Token); commitErr != nil {
		t.Fatalf("Commit after lease expiry: %v", commitErr)
	}
	got, ok, err := consumeWorkflowState(s, id)
	if err != nil {
		t.Fatalf("Claim after commit: %v", err)
	}
	if ok || got != nil {
		t.Fatal("successful consume left Redis pause state after claim sidecar expiry")
	}
}

func TestWorkflowRedisToolStateStore_CommitDoesNotDeleteReplacementPause(t *testing.T) {
	mr := miniredis.RunT(t)
	s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
		Address:   mr.Addr(),
		KeyPrefix: "test-commit-replace:",
	}, time.Hour)
	t.Cleanup(func() { _ = s.Close() })

	ctx := context.Background()
	const id = "commit-replace"
	first := makeTestState(id)
	first.DecisionName = "first"
	if _, err := s.Put(ctx, first); err != nil {
		t.Fatalf("Put first: %v", err)
	}
	claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || claim == nil {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}

	replacement := makeTestState(id)
	replacement.DecisionName = "second"
	if _, putErr := s.Put(ctx, replacement); putErr == nil {
		t.Fatal("Put replaced a live claim")
	}
	if replaceErr := s.Replace(ctx, config.DefaultRecipeName, id, claim.Token, replacement); replaceErr != nil {
		t.Fatalf("Replace: %v", replaceErr)
	}
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, claim.Token); commitErr == nil {
		t.Fatal("Commit after fenced Replace succeeded; the replacement pause should stay")
	}

	got, ok, err := consumeWorkflowState(s, id)
	if err != nil || !ok || got == nil {
		t.Fatalf("replacement pause missing after Replace: ok=%v err=%v", ok, err)
	}
	if got.DecisionName != "second" {
		t.Fatalf("replacement pause decision=%q, want second", got.DecisionName)
	}
}

func assertClaimLeaseBusyThenRecover(t *testing.T, s workflowToolStateStore, expire func()) {
	t.Helper()
	ctx := context.Background()
	const id = "lease-recover"
	if _, err := s.Put(ctx, makeTestState(id)); err != nil {
		t.Fatalf("Put: %v", err)
	}
	first, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || first == nil {
		t.Fatalf("first Claim: ok=%v err=%v", ok, err)
	}
	second, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil {
		t.Fatalf("busy Claim: %v", err)
	}
	if ok || second != nil {
		t.Fatal("second Claim took a held lease")
	}

	expire()
	recovered, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || recovered == nil {
		t.Fatalf("Claim after lease expiry: ok=%v err=%v", ok, err)
	}
	if err := s.Commit(ctx, config.DefaultRecipeName, id, recovered.Token); err != nil {
		t.Fatalf("Commit recovered claim: %v", err)
	}
}

func redisBackend(t *testing.T) struct {
	name  string
	store func() workflowToolStateStore
} {
	t.Helper()
	return struct {
		name  string
		store func() workflowToolStateStore
	}{
		name: "redis",
		store: func() workflowToolStateStore {
			mr := miniredis.RunT(t)
			return newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
				Address:   mr.Addr(),
				KeyPrefix: "test-ns:",
			}, time.Hour)
		},
	}
}

func makeUnclaimedBoundaryState(id string, unclaimedBytes int) *workflowPendingToolState {
	state := &workflowPendingToolState{
		ID:         id,
		CreatedAt:  time.Now().UTC().Truncate(time.Second),
		RecipeName: string(config.DefaultRecipeName),
	}
	const marker = "pad"
	state.DecisionName = marker
	base, err := json.Marshal(state)
	if err != nil {
		panic(err)
	}
	pad := unclaimedBytes - len(base)
	if pad < 0 {
		panic(fmt.Sprintf("base state %d already exceeds target %d", len(base), unclaimedBytes))
	}
	state.DecisionName = marker + strings.Repeat("x", pad)
	got, err := json.Marshal(state)
	if err != nil {
		panic(err)
	}
	if len(got) != unclaimedBytes {
		panic(fmt.Sprintf("boundary state %d bytes, want %d", len(got), unclaimedBytes))
	}
	return state
}

func TestStateStore_PutReservesClaimMetadata(t *testing.T) {
	target := maxStatePayloadBytes - maxWorkflowStateClaimMetadataBytes
	for _, tc := range []struct {
		name  string
		store func() workflowToolStateStore
	}{
		{
			name: "file",
			store: func() workflowToolStateStore {
				return newWorkflowFileToolStateStore(filepath.Join(t.TempDir(), "boundary"), time.Hour)
			},
		},
		{
			name: "redis",
			store: func() workflowToolStateStore {
				mr := miniredis.RunT(t)
				return newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
					Address:   mr.Addr(),
					KeyPrefix: "test-boundary:",
				}, time.Hour)
			},
		},
	} {
		t.Run(tc.name+"/exact", func(t *testing.T) {
			s := tc.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			id := "boundary-exact"
			if _, err := s.Put(ctx, makeUnclaimedBoundaryState(id, target)); err != nil {
				t.Fatalf("Put exact reserved boundary: %v", err)
			}
			claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
			if err != nil || !ok || claim == nil {
				t.Fatalf("Claim exact reserved boundary: ok=%v err=%v", ok, err)
			}
			if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, claim.Token); commitErr != nil {
				t.Fatalf("Commit exact reserved boundary: %v", commitErr)
			}
		})
		t.Run(tc.name+"/over", func(t *testing.T) {
			s := tc.store()
			t.Cleanup(func() { _ = s.Close() })
			_, err := s.Put(context.Background(), makeUnclaimedBoundaryState("boundary-over", target+1))
			if err == nil {
				t.Fatal("Put one byte over reserved boundary succeeded")
			}
			if !strings.Contains(err.Error(), "claim metadata") {
				t.Fatalf("over-boundary error = %v, want claim metadata reservation", err)
			}
		})
	}
}

func TestStateStore_RenewKeepsClaimPastLease(t *testing.T) {
	setWorkflowStateClaimLease(t, 80*time.Millisecond)
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			clock := newWorkflowStateManualClock()
			useWorkflowStateClock(t, s, clock)
			assertRenewKeepsClaimPastLease(t, s, clock.Advance)
		})
	}
	t.Run("redis", func(t *testing.T) {
		mr := miniredis.RunT(t)
		s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
			Address:   mr.Addr(),
			KeyPrefix: "test-renew:",
		}, time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		assertRenewKeepsClaimPastLease(t, s, func(step time.Duration) {
			time.Sleep(5 * time.Millisecond)
			mr.FastForward(step)
		})
	})
}

func assertRenewKeepsClaimPastLease(t *testing.T, s workflowToolStateStore, advance func(time.Duration)) {
	t.Helper()
	ctx := context.Background()
	const id = "renew-past-lease"
	if _, err := s.Put(ctx, makeTestState(id)); err != nil {
		t.Fatalf("Put: %v", err)
	}
	first, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || first == nil {
		t.Fatalf("first Claim: ok=%v err=%v", ok, err)
	}
	for i := 0; i < 4; i++ {
		if renewErr := s.Renew(ctx, config.DefaultRecipeName, id, first.Token); renewErr != nil {
			t.Fatalf("Renew[%d]: %v", i, renewErr)
		}
		advance(50 * time.Millisecond)
	}
	second, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil {
		t.Fatalf("Claim while renewed: %v", err)
	}
	if ok || second != nil {
		t.Fatal("concurrent retry claimed a renewed live workflow")
	}

	advance(120 * time.Millisecond)
	recovered, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || recovered == nil {
		t.Fatalf("Claim after renew stop: ok=%v err=%v", ok, err)
	}
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, first.Token); commitErr == nil {
		t.Fatal("stale holder Commit succeeded after a later claim")
	}
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, recovered.Token); commitErr != nil {
		t.Fatalf("Commit recovered claim: %v", commitErr)
	}
}

func TestStateStore_ClaimSnapshotSurvivesFailedResume(t *testing.T) {
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "failed-resume"
			original := makeTestState(id)
			original.DecisionName = "original-decision"
			original.Iteration = 2
			original.Streaming = false
			if _, err := s.Put(ctx, original); err != nil {
				t.Fatalf("Put: %v", err)
			}

			claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
			if err != nil || !ok || claim == nil || claim.State == nil {
				t.Fatalf("Claim: ok=%v err=%v", ok, err)
			}
			claim.State.Streaming = true
			claim.State.Iteration = 9
			claim.State.DecisionName = "mutated-decision"
			claim.State.AgentRequest = &openai.ChatCompletionNewParams{}
			if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
				t.Fatalf("Release after failed resume: %v", releaseErr)
			}

			retried, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
			if err != nil || !ok || retried == nil || retried.State == nil {
				t.Fatalf("retry Claim: ok=%v err=%v", ok, err)
			}
			if retried.State == claim.State {
				t.Fatal("retry Claim returned the mutated snapshot pointer")
			}
			if retried.State.Streaming || retried.State.Iteration != 2 || retried.State.DecisionName != "original-decision" {
				t.Fatalf("retry Claim saw failed-resume mutations: %+v", retried.State)
			}
			if retried.State.AgentRequest != nil {
				t.Fatal("retry Claim retained a mutated AgentRequest")
			}
			if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, retried.Token); commitErr != nil {
				t.Fatalf("Commit retried claim: %v", commitErr)
			}
		})
	}
}

func TestMemoryStateStore_PutAndClaimKeepStoredEntriesImmutable(t *testing.T) {
	s := newWorkflowMemoryToolStateStore(time.Hour)
	t.Cleanup(func() { _ = s.Close() })
	ctx := context.Background()
	const id = "put-isolation"
	original := makeTestState(id)
	original.DecisionName = "stored"
	if _, err := s.Put(ctx, original); err != nil {
		t.Fatalf("Put: %v", err)
	}
	original.DecisionName = "caller-mutated"

	claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || claim == nil || claim.State == nil {
		t.Fatalf("Claim: ok=%v err=%v", ok, err)
	}
	if claim.State == original {
		t.Fatal("Claim returned the caller's Put pointer")
	}
	if claim.State.DecisionName != "stored" {
		t.Fatalf("stored entry tracked caller mutation: %q", claim.State.DecisionName)
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 200; i++ {
			s.mu.Lock()
			s.cleanupLocked(time.Now().UTC())
			s.mu.Unlock()
		}
	}()
	claim.State.Streaming = true
	claim.State.Iteration++
	claim.State.DecisionName = "race-mutated"
	claim.State.CreatedAt = time.Now().UTC().Add(time.Hour)
	<-done
	if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
		t.Fatalf("Release: %v", releaseErr)
	}
	retried, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || retried == nil || retried.State == nil {
		t.Fatalf("retry Claim after race: ok=%v err=%v", ok, err)
	}
	if retried.State.Streaming || retried.State.Iteration != 0 || retried.State.DecisionName != "stored" {
		t.Fatalf("sweeper race published claim mutations: %+v", retried.State)
	}
	if retried.State.CreatedAt.After(original.CreatedAt.Add(time.Minute)) {
		t.Fatalf("sweeper race published CreatedAt mutation: %v", retried.State.CreatedAt)
	}
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, retried.Token); commitErr != nil {
		t.Fatalf("Commit: %v", commitErr)
	}
}

func TestStateStore_PutDoesNotOverrideLiveClaim(t *testing.T) {
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "live-put"
			original := makeTestState(id)
			original.DecisionName = "original"
			if _, err := s.Put(ctx, original); err != nil {
				t.Fatalf("Put: %v", err)
			}
			claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
			if err != nil || !ok || claim == nil {
				t.Fatalf("Claim: ok=%v err=%v", ok, err)
			}
			overwrite := makeTestState(id)
			overwrite.DecisionName = "stale"
			if _, putErr := s.Put(ctx, overwrite); putErr == nil {
				t.Fatal("Put overwrote a live claim")
			}
			if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
				t.Fatalf("Release: %v", releaseErr)
			}
			got, ok, err := consumeWorkflowState(s, id)
			if err != nil || !ok || got == nil {
				t.Fatalf("original pause missing: ok=%v err=%v", ok, err)
			}
			if got.DecisionName != "original" {
				t.Fatalf("live Put mutated stored decision=%q", got.DecisionName)
			}
		})
	}
}

func TestStateStore_ReplaceIsFencedToHeldToken(t *testing.T) {
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "fenced-replace"
			original := makeTestState(id)
			original.DecisionName = "original"
			if _, err := s.Put(ctx, original); err != nil {
				t.Fatalf("Put: %v", err)
			}
			first, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
			if err != nil || !ok || first == nil {
				t.Fatalf("first Claim: ok=%v err=%v", ok, err)
			}

			next := makeTestState(id)
			next.DecisionName = "re-pause"
			if replaceErr := s.Replace(ctx, config.DefaultRecipeName, id, "not-the-token", next); replaceErr == nil {
				t.Fatal("Replace accepted a foreign token")
			}

			if replaceErr := s.Replace(ctx, config.DefaultRecipeName, id, first.Token, next); replaceErr != nil {
				t.Fatalf("Replace with held token: %v", replaceErr)
			}
			got, ok, err := consumeWorkflowState(s, id)
			if err != nil || !ok || got == nil {
				t.Fatalf("re-pause missing: ok=%v err=%v", ok, err)
			}
			if got.DecisionName != "re-pause" {
				t.Fatalf("replaced decision=%q, want re-pause", got.DecisionName)
			}
		})
	}
}

func TestStateStore_StaleReplaceLosesToLiveClaimant(t *testing.T) {
	setWorkflowStateClaimLease(t, 80*time.Millisecond)
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			assertStaleReplaceLosesToLiveClaimant(t, s, func() {
				time.Sleep(120 * time.Millisecond)
			})
		})
	}
	t.Run("redis", func(t *testing.T) {
		mr := miniredis.RunT(t)
		s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
			Address:   mr.Addr(),
			KeyPrefix: "test-stale-replace:",
		}, time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		assertStaleReplaceLosesToLiveClaimant(t, s, func() {
			mr.FastForward(120 * time.Millisecond)
		})
	})
}

func assertStaleReplaceLosesToLiveClaimant(t *testing.T, s workflowToolStateStore, expire func()) {
	t.Helper()
	ctx := context.Background()
	const id = "stale-replace"
	if _, err := s.Put(ctx, makeTestState(id)); err != nil {
		t.Fatalf("Put: %v", err)
	}
	stale, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || stale == nil {
		t.Fatalf("stale Claim: ok=%v err=%v", ok, err)
	}
	expire()
	live, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || live == nil {
		t.Fatalf("live Claim: ok=%v err=%v", ok, err)
	}
	staleWrite := makeTestState(id)
	staleWrite.DecisionName = "stale-writer"
	if replaceErr := s.Replace(ctx, config.DefaultRecipeName, id, stale.Token, staleWrite); replaceErr == nil {
		t.Fatal("stale Replace overwrote the live claim")
	}
	if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, live.Token); releaseErr != nil {
		t.Fatalf("Release live claim: %v", releaseErr)
	}
	got, ok, err := consumeWorkflowState(s, id)
	if err != nil || !ok || got == nil {
		t.Fatalf("live pause missing: ok=%v err=%v", ok, err)
	}
	if got.DecisionName == "stale-writer" {
		t.Fatal("stale Replace published into the live pause")
	}
}

func TestStateStore_SweepSkipsLiveClaim(t *testing.T) {
	const id = "claimed-ttl"
	t.Run("memory", func(t *testing.T) {
		s := newWorkflowMemoryToolStateStore(50 * time.Millisecond)
		t.Cleanup(func() { _ = s.Close() })
		ctx := context.Background()
		if _, err := s.Put(ctx, makeTestState(id)); err != nil {
			t.Fatalf("Put: %v", err)
		}
		claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil || !ok || claim == nil {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		time.Sleep(80 * time.Millisecond)
		busy, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil {
			t.Fatalf("Claim after TTL while held: %v", err)
		}
		if ok || busy != nil {
			t.Fatal("TTL sweep deleted or released a live claim")
		}
		if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
			t.Fatalf("Release: %v", releaseErr)
		}
	})
	t.Run("file", func(t *testing.T) {
		s := newWorkflowFileToolStateStore(filepath.Join(t.TempDir(), "claimed-ttl"), 50*time.Millisecond)
		t.Cleanup(func() { _ = s.Close() })
		ctx := context.Background()
		if _, err := s.Put(ctx, makeTestState(id)); err != nil {
			t.Fatalf("Put: %v", err)
		}
		claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil || !ok || claim == nil {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		time.Sleep(80 * time.Millisecond)
		busy, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil {
			t.Fatalf("Claim after TTL while held: %v", err)
		}
		if ok || busy != nil {
			t.Fatal("TTL sweep deleted or released a live claim")
		}
		if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
			t.Fatalf("Release: %v", releaseErr)
		}
	})
	t.Run("redis", func(t *testing.T) {
		mr := miniredis.RunT(t)
		s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
			Address:   mr.Addr(),
			KeyPrefix: "test-claimed-ttl:",
		}, 50*time.Millisecond)
		t.Cleanup(func() { _ = s.Close() })
		ctx := context.Background()
		if _, err := s.Put(ctx, makeTestState(id)); err != nil {
			t.Fatalf("Put: %v", err)
		}
		claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil || !ok || claim == nil {
			t.Fatalf("Claim: ok=%v err=%v", ok, err)
		}
		mr.FastForward(80 * time.Millisecond)
		busy, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
		if err != nil {
			t.Fatalf("Claim after Redis TTL while held: %v", err)
		}
		if ok || busy != nil {
			t.Fatal("Redis TTL deleted a live claim")
		}
		if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, claim.Token); releaseErr != nil {
			t.Fatalf("Release: %v", releaseErr)
		}
	})
}

func TestStateStore_NamespacedIDIsNotUnscoped(t *testing.T) {
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "raw-id"
			if _, err := s.Put(ctx, makeTestState(id)); err != nil {
				t.Fatalf("Put: %v", err)
			}
			namespaced, err := workflowNamespacedStateID(config.DefaultRecipeName, id)
			if err != nil {
				t.Fatalf("namespace: %v", err)
			}
			claim, ok, err := s.Claim(ctx, config.DefaultRecipeName, namespaced)
			if errors.Is(err, errWorkflowStateUnscoped) {
				t.Fatal("namespaced id was reported unscoped")
			}
			if err != nil {
				t.Fatalf("Claim namespaced id: %v", err)
			}
			if ok || claim != nil {
				t.Fatal("Claim treated a namespaced key as a raw state id")
			}
			got, ok, err := consumeWorkflowState(s, id)
			if err != nil || !ok || got == nil {
				t.Fatalf("raw id consume: ok=%v err=%v", ok, err)
			}
		})
	}
}

func TestStateStore_StaleCommitAfterReplacementRelease(t *testing.T) {
	setWorkflowStateClaimLease(t, 80*time.Millisecond)
	for _, backend := range backends(t) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			assertStaleCommitAfterReplacementRelease(t, s, func() {
				time.Sleep(120 * time.Millisecond)
			})
		})
	}
	t.Run("redis", func(t *testing.T) {
		mr := miniredis.RunT(t)
		s := newWorkflowRedisToolStateStore(config.WorkflowStateRedisConfig{
			Address:   mr.Addr(),
			KeyPrefix: "test-stale-commit:",
		}, time.Hour)
		t.Cleanup(func() { _ = s.Close() })
		assertStaleCommitAfterReplacementRelease(t, s, func() {
			mr.FastForward(120 * time.Millisecond)
		})
	})
}

func assertStaleCommitAfterReplacementRelease(t *testing.T, s workflowToolStateStore, expire func()) {
	t.Helper()
	ctx := context.Background()
	const id = "stale-commit"
	if _, err := s.Put(ctx, makeTestState(id)); err != nil {
		t.Fatalf("Put: %v", err)
	}
	stale, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || stale == nil {
		t.Fatalf("stale Claim: ok=%v err=%v", ok, err)
	}
	expire()
	live, ok, err := s.Claim(ctx, config.DefaultRecipeName, id)
	if err != nil || !ok || live == nil {
		t.Fatalf("live Claim: ok=%v err=%v", ok, err)
	}
	if releaseErr := s.Release(ctx, config.DefaultRecipeName, id, live.Token); releaseErr != nil {
		t.Fatalf("Release live claim: %v", releaseErr)
	}
	if commitErr := s.Commit(ctx, config.DefaultRecipeName, id, stale.Token); commitErr == nil {
		t.Fatal("stale Commit succeeded after a replacement claimant released")
	}
	got, ok, err := consumeWorkflowState(s, id)
	if err != nil || !ok || got == nil {
		t.Fatalf("state missing after rejected stale Commit: ok=%v err=%v", ok, err)
	}
}

func TestStateStore_DistinctRecipesKeepIndependentState(t *testing.T) {
	recipes := []config.RecipeName{"tenant/a", "tenant_a", "tenant?a"}
	for _, backend := range append(backends(t), redisBackend(t)) {
		t.Run(backend.name, func(t *testing.T) {
			s := backend.store()
			t.Cleanup(func() { _ = s.Close() })
			ctx := context.Background()
			const id = "shared"
			for _, recipe := range recipes {
				state := makeTestState(id)
				state.RecipeName = string(recipe)
				state.DecisionName = string(recipe)
				if _, err := s.Put(ctx, state); err != nil {
					t.Fatalf("Put %s: %v", recipe, err)
				}
			}
			for _, recipe := range recipes {
				got, ok, err := consumeWorkflowStateForRecipe(s, recipe, id)
				if err != nil || !ok || got == nil {
					t.Fatalf("consume %s: ok=%v err=%v", recipe, ok, err)
				}
				if got.DecisionName != string(recipe) {
					t.Fatalf("recipe %s got decision %q", recipe, got.DecisionName)
				}
			}
		})
	}
}

func TestFileStateStore_LongRecipeNameUsesHashedFilename(t *testing.T) {
	for _, recipeLength := range []int{150, 170} {
		t.Run(fmt.Sprintf("recipe-%d", recipeLength), func(t *testing.T) {
			dir := t.TempDir()
			store := newWorkflowFileToolStateStore(dir, time.Hour)
			defer store.Close()

			recipe := config.RecipeName(strings.Repeat("a", recipeLength))
			id := strings.Repeat("b", 24)
			st := makeTestState(id)
			st.RecipeName = string(recipe)
			if _, err := store.Put(context.Background(), st); err != nil {
				t.Fatalf("Put: %v", err)
			}

			namespaced, err := workflowNamespacedStateID(recipe, id)
			if err != nil {
				t.Fatal(err)
			}
			plainPath := filepath.Join(dir, namespaced+".json")
			hashedPath := filepath.Join(dir, workflowStateStoreFileName(namespaced))
			if hashedPath == plainPath {
				t.Fatal("fixture did not require a hashed filename")
			}
			if _, statErr := os.Stat(plainPath); statErr == nil {
				t.Fatal("wrote unhashed namespaced filename")
			}
			if _, statErr := os.Stat(hashedPath); statErr != nil {
				t.Fatalf("hashed state missing: %v", statErr)
			}

			got, ok, consumeErr := consumeWorkflowStateForRecipe(store, recipe, id)
			if consumeErr != nil || !ok || got == nil {
				t.Fatalf("consume hashed state: ok=%v err=%v", ok, consumeErr)
			}
		})
	}
}
