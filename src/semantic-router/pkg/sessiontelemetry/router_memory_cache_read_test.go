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
