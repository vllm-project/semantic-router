package sessiontelemetry

import (
	"testing"
	"time"
)

// A read of the prompt that no answer reports dates the session's receipt,
// here and in the shared store, and leaves the usage it holds as it was.
func TestRecordCacheReadDatesTheReceipt(t *testing.T) {
	const sessionID = "kept-warm"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	answered := time.Now().Add(-10 * time.Minute)
	RecordCacheRead(sessionID, "opus", answered, answered) // no session yet: nothing to date
	RecordSessionUsage(SessionUsageParams{
		SessionID: sessionID, Model: "opus", PromptTokens: 30000, CacheWriteTokens: 29000, CompletionTokens: 40,
		CacheReported: true, Timestamp: answered,
	})

	read := answered.Add(9 * time.Minute)
	for _, step := range []struct {
		model       string
		since, want time.Time
	}{
		{"sonnet", answered, answered},
		{"opus", answered.Add(-time.Minute), answered}, // reads an earlier prompt of the session
		{"opus", answered, read},
	} {
		RecordCacheRead(sessionID, step.model, step.since, read)
		local, ok := PeekRouterSessionSnapshot(sessionID, time.Now())
		if !ok {
			t.Fatal("session is missing")
		}
		for name, got := range map[string]RouterSessionSnapshot{"this Router": local, "shared store": store.snapshot(t, sessionID)} {
			receipt := got.LastCacheReceipt
			if receipt == nil || !receipt.At.Equal(step.want) || receipt.Usage.CacheWriteTokens != 29000 {
				t.Errorf("%s: receipt %+v after a read of %s, want it dated %s", name, receipt, step.model, step.want)
			}
		}
	}
}

// Another Router that held the session's last answer already sees the read of
// the one that keeps the prompt warm, although no turn, time or token changed.
func TestAReadReachesTheOtherRouters(t *testing.T) {
	const sessionID = "kept-warm-elsewhere"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	answered := time.Now().Add(-10 * time.Minute)
	RecordSessionUsage(SessionUsageParams{
		SessionID: sessionID, Model: "opus", PromptTokens: 30000, CacheWriteTokens: 29000, CacheReported: true, Timestamp: answered,
	})
	elsewhere := store.snapshot(t, sessionID)
	receipt := *elsewhere.LastCacheReceipt
	receipt.At = answered.Add(9 * time.Minute)
	elsewhere.LastCacheReceipt = &receipt
	if err := store.Save(elsewhere, time.Hour); err != nil {
		t.Fatal(err)
	}

	for name, read := range map[string]func(string, time.Time) (RouterSessionSnapshot, bool){
		"peek": PeekRouterSessionSnapshot, "get": GetRouterSessionSnapshot,
	} {
		snapshot, ok := read(sessionID, time.Now())
		if !ok || snapshot.LastCacheReceipt == nil || !snapshot.LastCacheReceipt.At.Equal(receipt.At) {
			t.Errorf("%s: receipt %+v (found %v), want it dated %s", name, snapshot.LastCacheReceipt, ok, receipt.At)
		}
		if !snapshot.LastSeen.Equal(answered) {
			t.Errorf("%s: the session was last seen %s, want the answer's %s", name, snapshot.LastSeen, answered)
		}
	}
}

// A session compacts on another Router, so its prompt there is a new one. A read
// of the old prompt on this Router must not put the old usage back, under the
// time of the read, for every Router.
func TestAReadLeavesTheLaterPromptOfAnotherRouterAlone(t *testing.T) {
	const sessionID = "compacted-elsewhere"
	ResetRouterSessionMemoryForTesting()
	store := newCASSessionStateStore()
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	answered := time.Now().Add(-10 * time.Minute)
	RecordSessionUsage(SessionUsageParams{
		SessionID: sessionID, Model: "opus", PromptTokens: 150000, CacheWriteTokens: 149000, CacheReported: true, Timestamp: answered,
	})
	elsewhere := store.snapshot(t, sessionID)
	compacted := *elsewhere.LastCacheReceipt
	compacted.Usage.PromptTokens, compacted.Usage.CacheWriteTokens = 2000, 1900
	compacted.At = answered.Add(2 * time.Minute)
	elsewhere.LastCacheReceipt, elsewhere.LastSeen = &compacted, compacted.At
	elsewhere.CumulativePromptTokens += 2000
	if err := store.Save(elsewhere, time.Hour); err != nil {
		t.Fatal(err)
	}

	if RecordCacheRead(sessionID, "opus", answered, answered.Add(4*time.Minute)) {
		t.Error("the read of the old prompt dated the compacted one")
	}
	for name, snapshot := range map[string]RouterSessionSnapshot{
		"this Router": mustPeek(t, sessionID), "the shared store": store.snapshot(t, sessionID),
	} {
		receipt := snapshot.LastCacheReceipt
		if receipt == nil || receipt.Usage.PromptTokens != 2000 || !receipt.At.Equal(compacted.At) {
			t.Errorf("%s: receipt %+v, want the compacted prompt's 2000 tokens of %s", name, receipt, compacted.At)
		}
	}
}

func mustPeek(t *testing.T, sessionID string) RouterSessionSnapshot {
	t.Helper()
	snapshot, ok := PeekRouterSessionSnapshot(sessionID, time.Now())
	if !ok {
		t.Fatalf("session %q is not in memory", sessionID)
	}
	return snapshot
}
