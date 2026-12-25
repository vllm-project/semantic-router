package sessiontelemetry

import (
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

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

// Only the cold read blocks. Recording a decision also reads the store before saving.
type delayedLoadStore struct {
	fakeRouterSessionStateStore
	started chan struct{}
	resume  chan struct{}
	loading atomic.Bool
	repeat  bool
}

func (s *delayedLoadStore) Load(string) (RouterSessionSnapshot, bool, error) {
	if !s.loading.CompareAndSwap(false, true) {
		if s.repeat {
			return s.snapshot, true, nil
		}
		return RouterSessionSnapshot{}, false, nil
	}
	stale := s.snapshot
	close(s.started)
	<-s.resume
	return stale, true, nil
}

func TestHydrationDuringSessionDecision(t *testing.T) {
	now := time.Now()
	shared := RouterSessionSnapshot{
		SessionID: "race", CurrentModel: "old", LastSeen: now.Add(-time.Minute), CumulativePromptTokens: 42,
	}
	finish := startColdRead(t, shared, false, func() RouterSessionSnapshot {
		got, _ := GetRouterSessionSnapshot("race", now)
		return got
	})
	recorded := make(chan struct{})
	go func() {
		RecordSessionDecision(SessionDecisionParams{
			SessionID: "race", SelectedModel: "new", Timestamp: now.Add(-time.Second),
		})
		close(recorded)
	}()
	waitForSignal(t, recorded, "recording blocked on the shared load")
	loaded := finish()
	cached, _ := GetRouterSessionSnapshot("race", now)
	for source, got := range map[string]RouterSessionSnapshot{"reader": loaded, "cache": cached} {
		if got.CurrentModel != "new" || got.IdleFor != time.Second || got.CumulativePromptTokens != 42 {
			t.Errorf("%s got model %q, idle %v, prompt tokens %d; want new, 1s, 42",
				source, got.CurrentModel, got.IdleFor, got.CumulativePromptTokens)
		}
	}
}

// Pause the first shared read before another operation creates the local entry.
// Subsequent reads can either see the same snapshot or miss (fail open).
func startColdRead[T any](t *testing.T, shared RouterSessionSnapshot, repeat bool, read func() T) func() T {
	t.Helper()
	ResetForTesting()
	store := &delayedLoadStore{started: make(chan struct{}), resume: make(chan struct{}), repeat: repeat}
	store.snapshot = shared
	SetRouterSessionStateStore(store)
	resume := sync.OnceFunc(func() { close(store.resume) })
	t.Cleanup(func() {
		resume()
		SetRouterSessionStateStore(nil)
		ResetForTesting()
	})
	result := make(chan T, 1)
	go func() { result <- read() }()
	waitForSignal(t, store.started, "cold load did not start")
	return func() T {
		resume()
		got := <-result
		SetRouterSessionStateStore(nil)
		return got
	}
}

func TestHydrationConcurrentUpdates(t *testing.T) {
	now := time.Now()
	shared := RouterSessionSnapshot{
		SessionID: "race", UserID: "owner", LastSeen: now.Add(-time.Minute), TurnCount: 5,
		CurrentModel: "main", CurrentCandidate: steppedRef("main", "high"),
		LastDecisionName: "implement", CumulativePromptTokens: 42,
	}
	read := func() RouterSessionSnapshot {
		got, _ := GetRouterSessionSnapshot("race", now)
		return got
	}
	t.Run("higher shared turn count", func(t *testing.T) {
		finish := startColdRead(t, shared, true, read)
		RecordSessionDecision(SessionDecisionParams{SessionID: "race", SelectedModel: "new", Timestamp: now})
		loaded := finish()
		for _, got := range []RouterSessionSnapshot{loaded, read()} {
			if got.CurrentModel != "new" || got.TurnCount != 5 || got.CumulativePromptTokens != 42 {
				t.Errorf("older shared count displaced the local decision: %+v", got)
			}
		}
	})

	checkDecision := func(t *testing.T, got RouterSessionSnapshot) {
		t.Helper()
		if got.UserID != shared.UserID || got.CurrentModel != "main" || got.CurrentCandidate == nil || got.CurrentCandidate.ReasoningEffort != "high" ||
			got.LastDecisionName != "implement" || got.TurnCount != 5 || got.LastSeen.Before(now) {
			t.Errorf("missing shared decision or local activity: %+v", got)
		}
	}
	t.Run("window before first decision", func(t *testing.T) {
		ResetForTesting()
		t.Cleanup(func() {
			SetRouterSessionStateStore(nil)
			ResetForTesting()
		})
		ConfigureTurnOutcomeWindow("race", 8, 10*time.Minute, now)
		SetRouterSessionStateStore(&fakeRouterSessionStateStore{snapshot: shared, found: true})
		RecordSessionDecision(SessionDecisionParams{SessionID: "race", SelectedModel: "new", Timestamp: now})
		if got := read(); got.CurrentModel != "new" || got.TurnCount != 5 || got.OutcomeWindowSize != 8 {
			t.Errorf("lost first decision or configured window: %+v", got)
		}
	})
	t.Run("reservation", func(t *testing.T) {
		finish := startColdRead(t, shared, false, read)
		id := mustReserve(t, "race", 10, 100)
		checkDecision(t, finish())
		checkDecision(t, read())
		mustExceed(t, "race", 49, 100)
		ReleaseSessionTokens("race", id)
		mustReserve(t, "race", 58, 100)
	})
	t.Run("side usage", func(t *testing.T) {
		finish := startColdRead(t, shared, false, read)
		RecordSessionUsage(SessionUsageParams{SessionID: "race", Model: "tool", Apart: true, CompletionTokens: 10, Timestamp: now})
		loaded := finish()
		for _, got := range []RouterSessionSnapshot{loaded, read()} {
			checkDecision(t, got)
			if got.CumulativeCompletionTokens != 10 || got.CumulativePromptTokens != 42 {
				t.Errorf("lost usage: %+v", got)
			}
		}
	})
	t.Run("window configuration", func(t *testing.T) {
		remote := shared
		remote.OutcomeWindowSize, remote.OutcomeWindowTTLSeconds = 16, 3600
		finish := startColdRead(t, remote, false, read)
		ConfigureTurnOutcomeWindow("race", 8, 10*time.Minute, now)
		loaded := finish()
		for _, got := range []RouterSessionSnapshot{loaded, read()} {
			checkDecision(t, got)
			if got.OutcomeWindowSize != 8 || got.OutcomeWindowTTLSeconds != 600 {
				t.Errorf("lost local window policy: %+v", got)
			}
		}
	})
	t.Run("shared regression evidence", func(t *testing.T) {
		remote := shared
		remote.OutcomeWindowSize = 8
		remote.RecentOutcomes = []TurnOutcome{{RequestID: "shared", Timestamp: shared.LastSeen.UnixMilli(), Category: TurnRegression}}
		finish := startColdRead(t, remote, false, func() []TurnOutcome {
			return RecentTurnOutcomesWithPolicy("race", now, 8, time.Hour)
		})
		RecordSessionDecision(SessionDecisionParams{SessionID: "race", SelectedModel: "new", Timestamp: now})
		RecordTurnOutcome("race", TurnOutcome{RequestID: "local", Category: TurnProgress}, now)
		loaded := finish()
		for _, window := range [][]TurnOutcome{loaded, read().RecentOutcomes} {
			if len(window) != 2 || window[0].Category != TurnRegression || window[1].Category != TurnProgress {
				t.Errorf("want shared regression and local progress, got %+v", window)
			}
		}
	})
}

func TestHydrationRejectsPreviousLifetime(t *testing.T) {
	now := time.Now()
	shared := RouterSessionSnapshot{
		SessionID: "reused", LastSeen: now.Add(-routerMemoryTTL + time.Millisecond),
		UserID: "old-owner", CurrentModel: "expired", TurnCount: 5,
	}
	finish := startColdRead(t, shared, false, func() RouterSessionSnapshot {
		got, _ := GetRouterSessionSnapshot("reused", now)
		return got
	})
	later := now.Add(2 * time.Millisecond)
	ConfigureTurnOutcomeWindow("reused", 8, time.Hour, later)
	loaded := finish()
	cached, _ := GetRouterSessionSnapshot("reused", later)
	for _, got := range []RouterSessionSnapshot{loaded, cached} {
		if got.CurrentModel != "" || got.UserID != "" || got.TurnCount != 0 || got.OutcomeWindowSize != 8 {
			t.Errorf("previous lifetime leaked into new session: %+v", got)
		}
	}
}

func TestHydrationWindowAtReadTime(t *testing.T) {
	now := time.Now().Add(-2 * time.Second)
	shared := RouterSessionSnapshot{
		SessionID: "window", LastSeen: now.Add(-time.Second), OutcomeWindowSize: 1, OutcomeWindowTTLSeconds: 3600,
		RecentOutcomes: []TurnOutcome{mergeTestOutcome("before", now.Add(-time.Second))},
	}
	finish := startColdRead(t, shared, false, func() []TurnOutcome {
		return RecentTurnOutcomesWithPolicy("window", now, 1, time.Hour)
	})
	later := now.Add(time.Second)
	RecordTurnOutcome("window", TurnOutcome{RequestID: "after", Category: TurnProgress}, later)
	if window := finish(); len(window) != 1 || window[0].RequestID != "before" {
		t.Errorf("reader lost the regression at its timestamp: %+v", window)
	}
	if window := RecentTurnOutcomesWithPolicy("window", later, 1, time.Hour); len(window) != 1 || window[0].RequestID != "after" {
		t.Errorf("cache lost the later outcome: %+v", window)
	}
}

// Keep the store's read blocked while another session takes the cache slot.
type blockedFirstDecisionStore struct {
	*casSessionStateStore
	started chan struct{}
	resume  chan struct{}
	loadErr error
	loading atomic.Bool
}

func (s *blockedFirstDecisionStore) Load(id string) (RouterSessionSnapshot, bool, error) {
	if id == "first" && s.loading.CompareAndSwap(false, true) {
		close(s.started)
		<-s.resume
		if s.loadErr != nil {
			return RouterSessionSnapshot{}, false, s.loadErr
		}
	}
	return s.casSessionStateStore.Load(id)
}

// Expose only Load and Save to exercise stores without an atomic merger.
type saveOnlySessionStore struct{ RouterSessionStateStore }

func TestFirstDecisionPersistenceAfterEviction(t *testing.T) {
	for _, mode := range []string{"merge", "save"} {
		for _, load := range []string{"miss", "error", "older"} {
			t.Run(mode+"/"+load, func(t *testing.T) {
				ResetForTesting()
				orig := maxRouterSessions
				maxRouterSessions = 1
				store := &blockedFirstDecisionStore{
					casSessionStateStore: newCASSessionStateStore(),
					started:              make(chan struct{}), resume: make(chan struct{}),
				}
				resume := sync.OnceFunc(func() { close(store.resume) })
				t.Cleanup(func() {
					resume()
					SetRouterSessionStateStore(nil)
					maxRouterSessions = orig
					ResetForTesting()
				})
				now := time.Now()
				if load == "error" {
					store.loadErr = errors.New("shared read failed")
				}
				if load == "older" {
					err := store.Save(RouterSessionSnapshot{
						SessionID: "first", CurrentModel: "old", LastSeen: now.Add(-time.Minute),
						TurnCount: 1, CumulativePromptTokens: 42,
					}, routerMemoryTTL)
					if err != nil {
						t.Fatal(err)
					}
				}
				if mode == "merge" {
					SetRouterSessionStateStore(store)
				} else {
					SetRouterSessionStateStore(saveOnlySessionStore{store})
				}
				done := make(chan struct{})
				go func() {
					RecordSessionDecision(SessionDecisionParams{SessionID: "first", SelectedModel: "new", Timestamp: now})
					close(done)
				}()
				waitForSignal(t, store.started, "first decision did not read shared state")
				RecordSessionDecision(SessionDecisionParams{SessionID: "second", SelectedModel: "other", Timestamp: now})
				resume()
				waitForSignal(t, done, "first decision did not finish")
				SetRouterSessionStateStore(nil)
				if _, ok := GetRouterSessionSnapshot("second", now); !ok {
					t.Error("persistence evicted the newer session")
				}
				got := store.snapshot(t, "first")
				if got.CurrentModel != "new" || (load == "older" && got.CumulativePromptTokens != 42) {
					t.Errorf("lost the pending decision or shared history: %+v", got)
				}
			})
		}
	}
}

func TestFirstDecisionMergesSharedEvidenceOnce(t *testing.T) {
	ResetForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetForTesting()
	})
	now := time.Now()
	earlier := now.Add(-time.Minute)
	// Replaying the shared baseline must not create another observation.
	if err := store.Save(RouterSessionSnapshot{
		SessionID: "history", CurrentModel: "old", TurnCount: 1, LastSeen: earlier,
		RecentOutcomes: []TurnOutcome{mergeTestOutcome("", earlier)},
	}, routerMemoryTTL); err != nil {
		t.Fatal(err)
	}
	RecordSessionDecision(SessionDecisionParams{SessionID: "history", SelectedModel: "new", TurnIndex: 1, Timestamp: now})
	got := store.snapshot(t, "history")
	if got.CurrentModel != "new" || len(got.RecentOutcomes) != 1 || got.RecentOutcomes[0].Category != TurnRegression {
		t.Fatalf("expected one prior regression and the new decision: %+v", got)
	}
	RecordSessionUsage(SessionUsageParams{SessionID: "history", Model: "new", CompletionTokens: 1, Timestamp: now.Add(time.Second)})
	if got := store.snapshot(t, "history"); len(got.RecentOutcomes) != 1 {
		t.Errorf("the following usage replayed shared evidence: %+v", got.RecentOutcomes)
	}
}

func TestFirstDecisionOwnershipDuringLoad(t *testing.T) {
	for _, mode := range []string{"merge", "save"} {
		for _, activity := range []string{"reservation", "side usage", "dispatch"} {
			t.Run(mode+"/"+activity, func(t *testing.T) {
				ResetForTesting()
				store := &blockedFirstDecisionStore{
					casSessionStateStore: newCASSessionStateStore(),
					started:              make(chan struct{}), resume: make(chan struct{}),
				}
				resume := sync.OnceFunc(func() { close(store.resume) })
				t.Cleanup(func() {
					resume()
					SetRouterSessionStateStore(nil)
					ResetForTesting()
				})
				var backend RouterSessionStateStore = store
				if mode == "save" {
					backend = saveOnlySessionStore{store}
				}
				SetRouterSessionStateStore(backend)
				at := time.Now().Add(-time.Minute)
				done := make(chan struct{})
				go func() {
					RecordSessionDecision(SessionDecisionParams{
						SessionID: "first", SelectedModel: "original", DecisionTurn: 1, Timestamp: at,
					})
					close(done)
				}()
				waitForSignal(t, store.started, "first persistence did not start")
				later := at.Add(2 * time.Second)
				want, turn := "peer", 2
				switch activity {
				case "reservation":
					mustReserve(t, "first", 1, 100)
				case "side usage":
					RecordSessionUsage(SessionUsageParams{
						SessionID: "first", Model: "side", Apart: true, CompletionTokens: 1,
						CacheAccountingSource: "backend_reported", Timestamp: later,
					})
				case "dispatch":
					want, turn = "local", 3
					RecordSessionDecision(SessionDecisionParams{SessionID: "first", SelectedModel: want, DecisionTurn: turn, Timestamp: later})
				}
				// The peer's decision falls between the first dispatch and the
				// later local operation. Only another dispatch can supersede it.
				if err := store.Save(RouterSessionSnapshot{
					SessionID: "first", CurrentModel: "peer", TurnCount: 2, DecisionTurn: 2, LastSeen: at.Add(time.Second),
				}, routerMemoryTTL); err != nil {
					t.Fatal(err)
				}
				resume()
				waitForSignal(t, done, "first persistence blocked")
				got, _ := GetRouterSessionSnapshot("first", time.Now())
				if activity == "side usage" && (got.LastCacheAccountingSource != "backend_reported" || got.CumulativeCompletionTokens != 1) {
					t.Errorf("peer dispatch displaced local accounting: %+v", got)
				}
				if got.CurrentModel != want || got.DecisionTurn != turn || got.LastSeen.Before(later) {
					t.Errorf("want %s turn %d with local activity, got %+v", want, turn, got)
				}
				RecordSessionUsage(SessionUsageParams{SessionID: "first", Model: "side", Apart: true, Timestamp: time.Now()})
				if saved := store.snapshot(t, "first"); saved.CurrentModel != want || saved.DecisionTurn != turn {
					t.Errorf("usage wrote back the wrong decision: %+v", saved)
				}
			})
		}
	}
}

func TestHydrationReplaysOverlappingWindows(t *testing.T) {
	now := time.Now()
	at := now.Add(-time.Minute)
	event := mergeTestOutcome("", at)
	keyed := mergeTestOutcome("key", at.Add(time.Second))
	shared := RouterSessionSnapshot{
		SessionID: "history", LastSeen: now, CurrentModel: "main", TurnCount: 2,
		RecentOutcomes: []TurnOutcome{event, event, keyed},
	}
	read := func() []TurnOutcome {
		return RecentTurnOutcomesWithPolicy("history", now, 8, time.Hour)
	}
	check := func(t *testing.T, got []TurnOutcome) {
		t.Helper()
		if !slices.Equal(got, shared.RecentOutcomes) {
			t.Errorf("replay changed the window: %+v", got)
		}
	}
	snapshot := func() []TurnOutcome {
		got, _ := GetRouterSessionSnapshot("history", now)
		return got.RecentOutcomes
	}
	for name, slow := range map[string]func() []TurnOutcome{"session": snapshot, "outcomes": read} {
		t.Run(name, func(t *testing.T) {
			finish := startColdRead(t, shared, true, slow)
			check(t, snapshot())
			check(t, read())
			check(t, PeekRecentTurnOutcomesWithPolicy("history", now, 8, time.Hour))
			check(t, finish())
			check(t, snapshot())
		})
	}
}

func TestHydrationWindowMultiplicity(t *testing.T) {
	now := time.Now()
	event := mergeTestOutcome("", now.Add(-time.Minute))
	distinct := event
	distinct.Category = TurnProgress
	for left := 0; left <= 3; left++ {
		for right := 0; right <= 3; right++ {
			remote := slices.Repeat([]TurnOutcome{event}, left)
			local := append(slices.Repeat([]TurnOutcome{event}, right), distinct)
			want := append(slices.Repeat([]TurnOutcome{event}, max(left, right)), distinct)
			for range 3 {
				local = mergeTurnOutcomeWindows(remote, local, 8, time.Hour, now)
				if !slices.Equal(local, want) {
					t.Fatalf("overlap (%d,%d) got %+v, want %+v", left, right, local, want)
				}
			}
		}
	}
}

// Deliver the same set of loads in every order. Neither a count from an
// older snapshot nor activity after the decisions changes the winning model.
func TestHydrationLoadOrder(t *testing.T) {
	at := time.Now().Add(-time.Minute)
	for _, order := range []string{"012", "021", "102", "120", "201", "210"} {
		t.Run(order, func(t *testing.T) {
			ResetForTesting()
			t.Cleanup(ResetForTesting)
			RecordSessionDecision(SessionDecisionParams{SessionID: "order", SelectedModel: "local", Timestamp: at})
			RecordSessionUsage(SessionUsageParams{SessionID: "order", Model: "side", Apart: true, Timestamp: at.Add(3 * time.Second)})
			old := RouterSessionSnapshot{SessionID: "order", CurrentModel: "old", LastSeen: at.Add(-time.Second), TurnCount: 9}
			middle := RouterSessionSnapshot{SessionID: "order", CurrentModel: "middle", LastSeen: at.Add(time.Second), TurnCount: 2}
			latest := RouterSessionSnapshot{SessionID: "order", CurrentModel: "latest", LastSeen: at.Add(2 * time.Second), TurnCount: 3}
			loads := []RouterSessionSnapshot{old, middle, latest}
			for _, index := range order {
				hydrateRouterSessionSnapshot(loads[index-'0'], time.Now())
			}
			got, _ := GetRouterSessionSnapshot("order", time.Now())
			if got.CurrentModel != "latest" || got.TurnCount != 9 || !got.LastSeen.Equal(at.Add(3*time.Second)) {
				t.Errorf("load order %s changed live state: %+v", order, got)
			}
		})
	}
}

func TestHydrationReplayAtWindowBoundary(t *testing.T) {
	now := time.Now()
	a := mergeTestOutcome("", now)
	b := a
	b.Category = TurnProgress
	// Both snapshots report a. The local snapshot also has a second a.
	// Replaying the remote window must not alternate which event is last.
	remote := []TurnOutcome{a, b}
	local := []TurnOutcome{a, a}
	for range 3 {
		got := mergeTurnOutcomeWindows(remote, local, 2, time.Hour, now)
		if !slices.Equal(got, local) {
			t.Fatalf("replay displaced a local observation at the cutoff: %+v", got)
		}
		local = got
	}

	// The same rule applies to a store retry. A single copy contributed
	// locally must match the last copy retained by the previous merge.
	stored := []TurnOutcome{a, b, a}
	retried := mergeTurnOutcomeWindows(stored, []TurnOutcome{a}, 3, time.Hour, now)
	if !slices.Equal(retried, stored) {
		t.Fatalf("retry reordered observations with equal timestamps: %+v", retried)
	}
}
