package sessiontelemetry

import (
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelpricing"
)

func TestRouterSessionMemoryKeepsTheLatestCacheReceipt(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	at := time.Unix(1_800_000_000, 0)
	RecordSessionUsage(SessionUsageParams{
		SessionID: "sess-receipt", Model: "premium", PromptTokens: 20000, CachedPromptTokens: 18000,
		CacheWriteTokens: 1000, CacheWrite1hTokens: 1000, CompletionTokens: 500, CacheReported: true, Timestamp: at,
	})
	// An older response that completes late must not replace the newer receipt.
	RecordSessionUsage(SessionUsageParams{
		SessionID: "sess-receipt", Model: "cheap", PromptTokens: 10, CompletionTokens: 1, Timestamp: at.Add(-time.Second),
	})

	snapshot, ok := PeekRouterSessionSnapshot("sess-receipt", at)
	want := modelpricing.Receipt{
		Model: "premium",
		Usage: modelpricing.Usage{
			PromptTokens: 20000, CachedInputTokens: 18000, CacheWriteTokens: 1000,
			CacheWrite1hTokens: 1000, CompletionTokens: 500,
		},
		CacheReported: true,
		At:            at,
	}
	if !ok || snapshot.LastCacheReceipt == nil || *snapshot.LastCacheReceipt != want {
		t.Fatalf("last cache receipt = %+v, want %+v", snapshot.LastCacheReceipt, want)
	}

	payload, err := encodeRedisRouterSessionSnapshot(snapshot)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	decoded, found, err := decodeRedisRouterSessionSnapshot(payload, "sess-receipt")
	if err != nil || !found || decoded.LastCacheReceipt == nil || decoded.LastCacheReceipt.Usage != want.Usage ||
		!decoded.LastCacheReceipt.At.Equal(at) {
		t.Fatalf("shared store dropped the receipt: %+v %v %v", decoded.LastCacheReceipt, found, err)
	}

	// A backend that reports cache reads only marks its receipt so once it has
	// shown that it caches; the mark then carries over its cold turns on the
	// same model, survives the shared store, and means nothing without
	// reported counts.
	readsOnlyTurn := func(session, model string, read int, reported bool, at time.Time) *modelpricing.Receipt {
		RecordSessionUsage(SessionUsageParams{
			SessionID: session, Model: model, PromptTokens: 20000, CachedPromptTokens: read, CompletionTokens: 500,
			CacheReported: reported, CacheReadsOnly: true, Timestamp: at,
		})
		latest, _ := PeekRouterSessionSnapshot(session, at)
		return latest.LastCacheReceipt
	}
	for _, step := range []struct {
		name      string
		model     string
		read      int
		readsOnly bool
	}{
		{"a cold first turn has not shown caching (caching may be off)", "premium", 0, false},
		{"a cache read shows it", "premium", 18000, true},
		{"a later cold turn on the same model keeps it", "premium", 0, true},
		{"another model has not shown it", "cheap", 0, false},
	} {
		at = at.Add(time.Second)
		if got := readsOnlyTurn("sess-reads-only", step.model, step.read, true, at); got == nil || got.CacheReadsOnly != step.readsOnly {
			t.Fatalf("%s: receipt = %+v", step.name, got)
		}
	}
	if got := readsOnlyTurn("sess-unreported", "premium", 0, false, at); got == nil || got.CacheReadsOnly {
		t.Fatalf("unreported counts marked reads-only: %+v", got)
	}
	readsOnlyTurn("sess-reads-only", "cheap", 100, true, at.Add(time.Second))
	readsOnly, _ := PeekRouterSessionSnapshot("sess-reads-only", at.Add(time.Second))
	payload, err = encodeRedisRouterSessionSnapshot(readsOnly)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	if decoded, _, err := decodeRedisRouterSessionSnapshot(payload, "sess-reads-only"); err != nil ||
		decoded.LastCacheReceipt == nil || !decoded.LastCacheReceipt.CacheReadsOnly {
		t.Fatalf("shared store dropped the reads-only flag: %+v %v", decoded.LastCacheReceipt, err)
	}

	older := snapshot
	older.LastCacheReceipt = &modelpricing.Receipt{Model: "cheap", At: at.Add(-time.Minute)}
	for _, merged := range []RouterSessionSnapshot{
		mergeRouterSessionSnapshots(older, snapshot),
		mergeRouterSessionSnapshots(snapshot, older),
	} {
		if merged.LastCacheReceipt == nil || merged.LastCacheReceipt.Model != "premium" {
			t.Fatalf("merge kept the older receipt: %+v", merged.LastCacheReceipt)
		}
	}
}

func TestASumOfCallsReachesTheTotalsAndItsLastCallTheReceipt(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	at := time.Unix(1_800_000_000, 0)
	last := CallUsage{
		Usage:          modelpricing.Usage{PromptTokens: 20000, CachedInputTokens: 18000, CompletionTokens: 500},
		CacheReported:  true,
		CacheReadsOnly: true,
	}
	record := func(call CallUsage, at time.Time) RouterSessionSnapshot {
		RecordSessionUsage(SessionUsageParams{
			SessionID: "sess-sum", Model: "premium", PromptTokens: 80000, CachedPromptTokens: 72000, CacheWriteTokens: 3000,
			CompletionTokens: 2000, CacheReported: true, LastCall: &call, Timestamp: at,
		})
		snapshot, ok := PeekRouterSessionSnapshot("sess-sum", at)
		if !ok || snapshot.LastCacheReceipt == nil {
			t.Fatalf("no receipt: %+v", snapshot)
		}
		return snapshot
	}

	snapshot := record(last, at)
	if snapshot.CumulativePromptTokens != 80000 || snapshot.CumulativeCachedTokens != 72000 ||
		snapshot.CumulativeCacheWriteTokens != 3000 || snapshot.CumulativeCompletionTokens != 2000 {
		t.Fatalf("the totals lost the sum: %+v", snapshot)
	}
	want := modelpricing.Receipt{Model: "premium", Usage: last.Usage, CacheReported: true, CacheReadsOnly: true, At: at}
	if *snapshot.LastCacheReceipt != want {
		t.Fatalf("last cache receipt = %+v, want %+v", *snapshot.LastCacheReceipt, want)
	}

	// A last call that is not known leaves a receipt without cache counts.
	at = at.Add(time.Second)
	if got := *record(CallUsage{}, at).LastCacheReceipt; got != (modelpricing.Receipt{Model: "premium", At: at}) {
		t.Fatalf("unknown last call: receipt = %+v", got)
	}
}
