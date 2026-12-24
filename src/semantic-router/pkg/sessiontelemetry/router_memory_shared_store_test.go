package sessiontelemetry

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type fakeRouterSessionStateStore struct {
	snapshot RouterSessionSnapshot
	found    bool
	saved    int
}

func (f *fakeRouterSessionStateStore) Load(string) (RouterSessionSnapshot, bool, error) {
	return f.snapshot, f.found, nil
}

func (f *fakeRouterSessionStateStore) Save(
	snapshot RouterSessionSnapshot,
	_ time.Duration,
) error {
	f.snapshot = snapshot
	f.found = true
	f.saved++
	return nil
}

func (f *fakeRouterSessionStateStore) Close() error { return nil }

type blockingRouterSessionStateStore struct {
	saveStarted     chan struct{}
	allowSave       chan struct{}
	startOnce       sync.Once
	activeSave      atomic.Bool
	closeDuringSave atomic.Bool
	closeCalls      atomic.Int32
}

func (s *blockingRouterSessionStateStore) Load(string) (RouterSessionSnapshot, bool, error) {
	return RouterSessionSnapshot{}, false, nil
}

func (s *blockingRouterSessionStateStore) Save(RouterSessionSnapshot, time.Duration) error {
	s.activeSave.Store(true)
	defer s.activeSave.Store(false)
	s.startOnce.Do(func() {
		close(s.saveStarted)
	})
	<-s.allowSave
	return nil
}

func (s *blockingRouterSessionStateStore) Close() error {
	if s.activeSave.Load() {
		s.closeDuringSave.Store(true)
	}
	s.closeCalls.Add(1)
	return nil
}

func TestRouterSessionStateStoreRestoresAfterLocalReset(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	store := &fakeRouterSessionStateStore{}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})

	RecordSessionDecision(SessionDecisionParams{
		SessionID:     "session-a",
		SelectedModel: "model-a",
		Timestamp:     time.Now(),
	})
	if store.saved == 0 {
		t.Fatal("shared store did not receive session snapshot")
	}

	ResetRouterSessionMemoryForTesting()
	snapshot, ok := GetRouterSessionSnapshot("session-a", time.Now())
	if !ok {
		t.Fatal("shared session snapshot was not restored")
	}
	if snapshot.CurrentModel != "model-a" {
		t.Fatalf("restored model = %q", snapshot.CurrentModel)
	}
}

func TestPublishedStoreOperationLeaseSurvivesDoubleSwap(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	firstSlot := NewRouterSessionStateStoreSlot(&fakeRouterSessionStateStore{})
	secondStore := &blockingRouterSessionStateStore{
		saveStarted: make(chan struct{}),
		allowSave:   make(chan struct{}),
	}
	secondSlot := NewRouterSessionStateStoreSlot(secondStore)
	thirdSlot := NewRouterSessionStateStoreSlot(&fakeRouterSessionStateStore{})
	var releaseSave sync.Once
	t.Cleanup(func() {
		releaseSave.Do(func() {
			close(secondStore.allowSave)
		})
		PublishRouterSessionStateStore(nil)
		_ = firstSlot.RetireAndClose()
		_ = secondSlot.RetireAndClose()
		_ = thirdSlot.RetireAndClose()
		ResetRouterSessionMemoryForTesting()
	})

	// G1 is still active when G1 -> G2 publishes S2. Its next persistence
	// operation therefore leases S2 and deliberately blocks inside Save.
	PublishRouterSessionStateStore(firstSlot)
	PublishRouterSessionStateStore(secondSlot)
	saveDone := make(chan struct{})
	go func() {
		RecordSessionDecision(SessionDecisionParams{
			SessionID:     "g1-long-stream",
			SelectedModel: "model-a",
			Timestamp:     time.Now(),
		})
		close(saveDone)
	}()
	waitForSignal(t, secondStore.saveStarted, "S2 Save did not start")

	// G2 -> G3 retires S2 even though G2 itself has no request leases. S2's
	// operation lease must keep Close blocked until the G1 operation returns.
	PublishRouterSessionStateStore(thirdSlot)
	retireDone := make(chan error, 1)
	go func() {
		retireDone <- secondSlot.RetireAndClose()
	}()
	waitForSignal(t, secondSlot.retiredCh, "S2 retirement did not start")
	if got := secondStore.closeCalls.Load(); got != 0 {
		t.Fatalf("S2 close calls while Save is leased = %d, want 0", got)
	}
	if _, release, acquired := secondSlot.acquire(); acquired {
		release()
		t.Fatal("retired S2 accepted a new operation lease")
	}

	releaseSave.Do(func() {
		close(secondStore.allowSave)
	})
	waitForSignal(t, saveDone, "S2 Save did not finish")
	select {
	case err := <-retireDone:
		if err != nil {
			t.Fatalf("S2 retirement error = %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("S2 retirement did not finish")
	}
	if got := secondStore.closeCalls.Load(); got != 1 {
		t.Fatalf("S2 close calls after Save release = %d, want 1", got)
	}
	if secondStore.closeDuringSave.Load() {
		t.Fatal("S2 was closed while its Save operation was still active")
	}
}

func waitForSignal(t *testing.T, signal <-chan struct{}, failure string) {
	t.Helper()
	select {
	case <-signal:
	case <-time.After(time.Second):
		t.Fatal(failure)
	}
}

func TestPeekSharedSessionSnapshotClonesProgressEvidence(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	now := time.Now()
	store := &fakeRouterSessionStateStore{found: true, snapshot: RouterSessionSnapshot{
		SessionID: "peek-progress", LastSeen: now, SwitchTimestamps: []int64{now.UnixMilli()},
		RecentOutcomes: []TurnOutcome{{Timestamp: now.UnixMilli(), Category: TurnRegression}},
	}}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() { SetRouterSessionStateStore(nil); ResetRouterSessionMemoryForTesting() })
	got, ok := PeekRouterSessionSnapshot("peek-progress", now)
	if !ok {
		t.Fatal("shared snapshot missing")
	}
	got.SwitchTimestamps[0] = 0
	got.RecentOutcomes[0].Category = TurnMissing
	if store.snapshot.SwitchTimestamps[0] != now.UnixMilli() || store.snapshot.RecentOutcomes[0].Category != TurnRegression {
		t.Fatal("preview snapshot aliases shared progress state")
	}
	store.snapshot.SwitchTimestamps[0] = 1
	store.snapshot.RecentOutcomes[0].Category = TurnProgress
	if got.SwitchTimestamps[0] != 0 || got.RecentOutcomes[0].Category != TurnMissing {
		t.Fatal("later shared updates changed captured snapshot")
	}
	globalRouterSessionMemory.mu.Lock()
	hydrated := len(globalRouterSessionMemory.sessions)
	globalRouterSessionMemory.mu.Unlock()
	if hydrated != 0 || store.saved != 0 {
		t.Fatal("snapshot peek mutated live/shared storage")
	}
}

// A session whose requests reach two Routers holds the step its last turn was
// served with: a Router that served an earlier turn reads the newer step
// another Router recorded in the shared store, its effort included, and a
// shared snapshot older than its own never replaces it.
func TestRouterSessionSnapshotPrefersAnotherRoutersNewerTurn(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	store := &fakeRouterSessionStateStore{}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	first := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{
		SessionID: "session-a", SelectedModel: "strong",
		SelectedCandidate: steppedRef("strong", "high"),
		DecisionName:      "implement", UserTurn: true, Timestamp: first,
	})
	escalated := store.snapshot
	escalated.CurrentModel = "other-family"
	escalated.CurrentCandidate = steppedRef("other-family", "high")
	escalated.TurnCount++
	escalated.LastSeen = first.Add(30 * time.Second)
	store.snapshot = escalated

	snapshot, ok := GetRouterSessionSnapshot("session-a", time.Now())
	if !ok || snapshot.CurrentModel != "other-family" || snapshot.CurrentCandidate == nil || snapshot.CurrentCandidate.ReasoningEffort != "high" {
		t.Fatalf("snapshot = %+v (found %v), want the other Router's newer step other-family at high", snapshot, ok)
	}
	if peek, _ := PeekRouterSessionSnapshot("session-a", time.Now()); peek.CurrentModel != "other-family" {
		t.Fatalf("this Router's entry still holds %q after reading the newer step", peek.CurrentModel)
	}

	stale := escalated
	stale.CurrentModel, stale.CurrentCandidate = "strong", &config.ModelRef{Model: "strong"}
	stale.TurnCount--
	stale.LastSeen = first
	RecordSessionDecision(SessionDecisionParams{
		SessionID: "session-a", SelectedModel: "other-family", SelectedCandidate: escalated.CurrentCandidate,
		DecisionName: "keep", UserTurn: true, Timestamp: time.Now(),
	})
	store.snapshot = stale
	if snapshot, _ := GetRouterSessionSnapshot("session-a", time.Now()); snapshot.CurrentModel != "other-family" {
		t.Fatalf("an older shared snapshot replaced this Router's newer step: %q", snapshot.CurrentModel)
	}
}

// steppedRef is model at effort, reasoning on.
func steppedRef(model, effort string) *config.ModelRef {
	on := true
	ref := &config.ModelRef{Model: model}
	ref.UseReasoning, ref.ReasoningEffort = &on, effort
	return ref
}

func TestHydrationEnforcesSessionCap(t *testing.T) {
	ResetForTesting()
	orig := maxRouterSessions
	maxRouterSessions = 1
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		maxRouterSessions = orig
		ResetForTesting()
	})

	now := time.Now()
	RecordSessionDecision(SessionDecisionParams{
		SessionID: "old", SelectedModel: "local", Timestamp: now.Add(-time.Minute),
	})
	SetRouterSessionStateStore(&fakeRouterSessionStateStore{
		found: true, snapshot: RouterSessionSnapshot{SessionID: "new", LastSeen: now, CurrentModel: "shared"},
	})
	if _, ok := GetRouterSessionSnapshot("new", now); !ok {
		t.Fatal("shared session was not loaded")
	}
	SetRouterSessionStateStore(nil)
	if got := routerSessionCount(); got != maxRouterSessions {
		t.Fatalf("hydration left %d sessions, want %d", got, maxRouterSessions)
	}
	if got, ok := GetRouterSessionSnapshot("new", now); !ok || got.CurrentModel != "shared" {
		t.Fatal("hydrated session did not replace the oldest session")
	}
}
