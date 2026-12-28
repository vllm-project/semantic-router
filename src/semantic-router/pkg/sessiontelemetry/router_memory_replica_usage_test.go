package sessiontelemetry

import (
	"testing"
	"time"
)

// anotherRouterRecordsATurn writes the session's next turn to the shared store
// the way a second Router does, with the usage that Router has seen.
func anotherRouterRecordsATurn(t *testing.T, store *casSessionStateStore, sessionID, model string, prompt int64, at time.Time) {
	t.Helper()
	next := store.snapshot(t, sessionID)
	next.TurnCount++
	next.CurrentModel = model
	next.CumulativePromptTokens += prompt
	next.LastSeen = at
	if err := store.Merge(next, routerMemoryTTL); err != nil {
		t.Fatalf("other Router's turn: %v", err)
	}
}

// A turn's usage arrives when its answer ends, often after another Router has
// recorded the session's next turn. It must still count: in the shared store,
// and in the memory this Router reads back.
func TestUsageCountsAfterAnotherRoutersLaterTurn(t *testing.T) {
	const sessionID = "overlapping-turns"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store, sessionID, "model-b", 300, start.Add(10*time.Second))

	RecordSessionUsage(SessionUsageParams{
		SessionID: sessionID, Model: "model-a",
		PromptTokens: 1000, CachedPromptTokens: 800, CompletionTokens: 200, Cost: 0.5,
		CacheReported: true, Timestamp: start.Add(20 * time.Second),
	})

	local, ok := GetRouterSessionSnapshot(sessionID, start.Add(21*time.Second))
	if !ok {
		t.Fatal("session is missing")
	}
	for name, got := range map[string]RouterSessionSnapshot{"shared store": store.snapshot(t, sessionID), "this Router": local} {
		if got.CumulativePromptTokens != 1300 || got.CumulativeCompletionTokens != 200 || got.CumulativeCost != 0.5 {
			t.Errorf("%s: prompt %d, completion %d, cost %v; want both turns counted: 1300, 200, 0.5",
				name, got.CumulativePromptTokens, got.CumulativeCompletionTokens, got.CumulativeCost)
		}
		if got.LastCacheReceipt == nil || got.LastCacheReceipt.Usage.CachedInputTokens != 800 {
			t.Errorf("%s: cache receipt %+v, want the one of the answer that just ended", name, got.LastCacheReceipt)
		}
		if got.CurrentModel != "model-b" || got.TurnCount != 2 {
			t.Errorf("%s: model %q at turn %d, want the later turn's model-b at 2", name, got.CurrentModel, got.TurnCount)
		}
	}
}

// The outcome of a turn that ends late feeds the progress gate of every Router,
// and the later turn keeps the session's model.
func TestTurnOutcomeCountsAfterAnotherRoutersLaterTurn(t *testing.T) {
	const sessionID = "overlapping-outcomes"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store, sessionID, "model-b", 300, start.Add(10*time.Second))

	RecordTurnOutcome(sessionID, TurnOutcome{RequestID: "late", Model: "model-a", Category: TurnRegression}, start.Add(20*time.Second))

	got := store.snapshot(t, sessionID)
	if len(got.RecentOutcomes) != 1 || got.RecentOutcomes[0].RequestID != "late" {
		t.Errorf("outcomes %+v, want the late turn's", got.RecentOutcomes)
	}
	if got.CurrentModel != "model-b" || got.TurnCount != 2 {
		t.Errorf("model %q at turn %d, want the later turn's model-b at 2", got.CurrentModel, got.TurnCount)
	}
}

// A Router that has no entry for the session yet adds an answer's usage to the
// totals the others recorded.
func TestUsageOnAColdRouterAddsToTheSharedTotals(t *testing.T) {
	const sessionID = "cold-router"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	now := time.Now()
	seed := RouterSessionSnapshot{SessionID: sessionID, CurrentModel: "model-a", TurnCount: 3, CumulativePromptTokens: 5000, LastSeen: now.Add(-time.Minute)}
	if err := store.Save(seed, routerMemoryTTL); err != nil {
		t.Fatalf("seed: %v", err)
	}

	RecordSessionUsage(SessionUsageParams{SessionID: sessionID, Model: "model-a", PromptTokens: 1000, Timestamp: now})

	if got := store.snapshot(t, sessionID); got.CumulativePromptTokens != 6000 || got.TurnCount != 3 {
		t.Fatalf("prompt %d at turn %d, want 6000 at 3", got.CumulativePromptTokens, got.TurnCount)
	}
}

// The progress gate sets its window on this Router only. The outcome of a late
// turn must still be kept by that window, not by the default one, after another
// Router's later turn is read.
func TestOutcomeWindowSurvivesAnotherRoutersLaterTurn(t *testing.T) {
	const sessionID = "configured-window"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store, sessionID, "model-b", 300, start.Add(10*time.Second))

	ConfigureTurnOutcomeWindow(sessionID, 20, 2*defaultRecentWindowTTL, start.Add(15*time.Second))
	RecordTurnOutcome(sessionID, TurnOutcome{RequestID: "early", Model: "model-a", Category: TurnRegression}, start.Add(-defaultRecentWindowTTL))

	if got := store.snapshot(t, sessionID); len(got.RecentOutcomes) != 1 || got.OutcomeWindowSize != 20 {
		t.Errorf("outcomes %+v in a window of %d, want the one that only the configured window keeps", got.RecentOutcomes, got.OutcomeWindowSize)
	}
}

// loadHookStore runs a function once, after a load has read the stored session.
type loadHookStore struct {
	*casSessionStateStore
	afterLoad func()
}

func (s *loadHookStore) Load(sessionID string) (RouterSessionSnapshot, bool, error) {
	snapshot, found, err := s.casSessionStateStore.Load(sessionID)
	if hook := s.afterLoad; hook != nil {
		s.afterLoad = nil
		hook()
	}
	return snapshot, found, err
}

// This Router can record the session's next turn while it reads another
// Router's turn for an answer that just ended. The read must not undo it.
func TestLocalTurnDuringTheReadIsKept(t *testing.T) {
	const sessionID = "turn-during-read"
	ResetRouterSessionMemoryForTesting()
	store := &loadHookStore{casSessionStateStore: newCASSessionStateStore()}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	anotherRouterRecordsATurn(t, store.casSessionStateStore, sessionID, "model-b", 300, start.Add(10*time.Second))

	store.afterLoad = func() {
		RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-c", Timestamp: start.Add(15 * time.Second)})
	}
	RecordSessionUsage(SessionUsageParams{SessionID: sessionID, Model: "model-a", PromptTokens: 1000, Timestamp: start.Add(20 * time.Second)})

	local, ok := GetRouterSessionSnapshot(sessionID, start.Add(21*time.Second))
	if !ok {
		t.Fatal("session is missing")
	}
	for name, got := range map[string]RouterSessionSnapshot{"shared store": store.snapshot(t, sessionID), "this Router": local} {
		if got.CurrentModel != "model-c" || got.CumulativePromptTokens != 1300 {
			t.Errorf("%s: model %q with %d prompt tokens, want model-c with 1300", name, got.CurrentModel, got.CumulativePromptTokens)
		}
	}
}

// onRouter runs step with the session memory of another Router that shares the
// store.
func onRouter(memory *routerSessionMemoryStore, step func()) {
	own := globalRouterSessionMemory
	globalRouterSessionMemory = memory
	defer func() { globalRouterSessionMemory = own }()
	step()
}

// An answer can carry an earlier time than the turn another Router recorded,
// when the clocks differ or the usage settles late. The later turn keeps its
// time, and that Router's own usage is added to the answer's.
func TestEarlierUsageKeepsTheLaterTurnsTime(t *testing.T) {
	const sessionID = "earlier-usage"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	start := time.Now().Add(-time.Minute)
	later := start.Add(30 * time.Second)
	other := &routerSessionMemoryStore{sessions: make(map[string]*routerSessionState), nowFn: time.Now}
	RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-a", Timestamp: start})
	onRouter(other, func() {
		RecordSessionDecision(SessionDecisionParams{SessionID: sessionID, SelectedModel: "model-b", TurnIndex: 1, Timestamp: later})
	})

	RecordSessionUsage(SessionUsageParams{SessionID: sessionID, Model: "model-a", PromptTokens: 1000, Timestamp: start.Add(20 * time.Second)})

	globalRouterSessionMemory.mu.Lock()
	lastSeen := globalRouterSessionMemory.sessions[sessionID].lastSeen
	globalRouterSessionMemory.mu.Unlock()
	if !lastSeen.Equal(store.snapshot(t, sessionID).LastSeen) || lastSeen.Before(later.Truncate(time.Millisecond)) {
		t.Errorf("last seen %v, want the later turn's %v", lastSeen, later)
	}

	onRouter(other, func() {
		if peek, _ := PeekRouterSessionSnapshot(sessionID, later); peek.CumulativePromptTokens != 1000 || peek.CurrentModel != "model-b" {
			t.Errorf("a preview sees %d prompt tokens and model %q, want 1000 and model-b", peek.CumulativePromptTokens, peek.CurrentModel)
		}
		RecordSessionUsage(SessionUsageParams{SessionID: sessionID, Model: "model-b", PromptTokens: 300, Timestamp: later.Add(10 * time.Second)})
	})
	if got := store.snapshot(t, sessionID); got.CumulativePromptTokens != 1300 || got.CurrentModel != "model-b" || got.TurnCount != 2 {
		t.Errorf("prompt %d, model %q at turn %d, want both answers' 1300 and model-b at 2", got.CumulativePromptTokens, got.CurrentModel, got.TurnCount)
	}
}
