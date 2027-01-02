package sessiontelemetry

import (
	"encoding/json"
	"math"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestSessionUsageObservationYieldsToDispatchOwnership(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	RecordSessionUsage(SessionUsageParams{SessionID: "usage-only", Model: "small", PromptTokens: 10})
	snapshot, ok := GetRouterSessionSnapshot("usage-only", time.Now())
	if !ok || snapshot.CurrentModel != "small" || snapshot.TurnCount != 0 || snapshot.CumulativePromptTokens != 10 {
		t.Fatalf("usage-only flow must retain its observed model: %+v, found=%t", snapshot, ok)
	}
	RecordSessionDecision(SessionDecisionParams{SessionID: "usage-only", SelectedModel: "frontier", DecisionName: "reasoning"})
	RecordSessionUsage(SessionUsageParams{SessionID: "usage-only", Model: "small", PromptTokens: 15})
	snapshot, ok = GetRouterSessionSnapshot("usage-only", time.Now())
	if !ok || snapshot.CurrentModel != "frontier" || snapshot.TurnCount != 1 || snapshot.CumulativePromptTokens != 25 {
		t.Fatalf("usage must defer to the dispatch owner without losing tokens: %+v, found=%t", snapshot, ok)
	}
}

func TestLateSessionUsagePreservesLatestDecision(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	RecordSessionDecision(SessionDecisionParams{
		SessionID: "overlap", SelectedModel: "small", DecisionName: "simple",
	})
	RecordSessionDecision(SessionDecisionParams{
		SessionID: "overlap", SelectedModel: "frontier", DecisionName: "reasoning", TurnIndex: 1,
		ActiveToolLoop: true, Policy: map[string]interface{}{"decision_reason": "switch_allowed"},
	})
	RecordSessionUsage(SessionUsageParams{SessionID: "overlap", Model: "frontier", PromptTokens: 20, Cost: .02})
	RecordSessionUsage(SessionUsageParams{SessionID: "overlap", Model: "small", PromptTokens: 10, Cost: .01})
	snapshot, ok := GetRouterSessionSnapshot("overlap", time.Now())
	if !ok || snapshot.CurrentModel != "frontier" || snapshot.LastDecisionName != "reasoning" ||
		!snapshot.ActiveToolLoop || snapshot.LastDecisionReason != "switch_allowed" ||
		snapshot.TurnCount != 2 || snapshot.SwitchCount != 1 {
		t.Fatalf("late usage changed the latest decision: %+v, found=%t", snapshot, ok)
	}
	if snapshot.CumulativePromptTokens != 30 || math.Abs(snapshot.CumulativeCost-.03) > 1e-9 {
		t.Fatalf("late usage must still be billed: %+v", snapshot)
	}
}

func TestRouterSessionMemoryPreservesExactCandidate(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	enabled := true
	candidate := config.ModelRef{Model: "model", LoRAName: "adapter", ModelReasoningControl: config.ModelReasoningControl{
		UseReasoning: &enabled, ReasoningEffort: "high",
	}}
	RecordSessionDecision(SessionDecisionParams{SessionID: "exact", SelectedModel: "model", SelectedCandidate: &candidate, Timestamp: now})
	enabled = false
	candidate.ReasoningEffort = "low"
	snapshot, ok := GetRouterSessionSnapshot("exact", now)
	if !ok || snapshot.CurrentCandidate == nil || snapshot.CurrentCandidate.ReasoningEffort != "high" || !*snapshot.CurrentCandidate.UseReasoning {
		t.Fatalf("recorded candidate was mutated: %+v", snapshot.CurrentCandidate)
	}
	encoded, err := json.Marshal(snapshot)
	if err != nil {
		t.Fatal(err)
	}
	var restored RouterSessionSnapshot
	if err := json.Unmarshal(encoded, &restored); err != nil {
		t.Fatal(err)
	}
	hydrateRouterSessionSnapshot(restored, now)
	*restored.CurrentCandidate.UseReasoning = false
	restored.CurrentCandidate.ReasoningEffort = "low"
	snapshot, _ = GetRouterSessionSnapshot("exact", now)
	if snapshot.CurrentCandidate == nil || snapshot.CurrentCandidate.ReasoningEffort != "high" || !*snapshot.CurrentCandidate.UseReasoning || snapshot.CurrentCandidate.LoRAName != "adapter" {
		t.Fatalf("restored candidate lost identity: %+v", snapshot.CurrentCandidate)
	}
	*snapshot.CurrentCandidate.UseReasoning = false
	snapshot, _ = GetRouterSessionSnapshot("exact", now)
	if !*snapshot.CurrentCandidate.UseReasoning {
		t.Fatal("snapshot mutation changed stored candidate")
	}
	RecordSessionUsage(SessionUsageParams{SessionID: "exact", Model: "adapter", Timestamp: now})
	snapshot, _ = GetRouterSessionSnapshot("exact", now)
	if snapshot.CurrentCandidate == nil || snapshot.CurrentModel != "model" {
		t.Fatal("LoRA usage discarded the selected candidate")
	}
	RecordSessionUsage(SessionUsageParams{SessionID: "exact", Model: "rerouted", Timestamp: now})
	snapshot, _ = GetRouterSessionSnapshot("exact", now)
	if snapshot.CurrentCandidate == nil || snapshot.CurrentCandidate.ReasoningEffort != "high" || snapshot.CurrentModel != "model" {
		t.Fatal("late response usage changed the exact dispatch owner")
	}
}

func TestRouterSessionMemoryRecordsDecisionAndUsage(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	base := time.Date(2026, time.May, 30, 10, 0, 0, 0, time.UTC)
	setRouterSessionMemoryNowForTesting(func() time.Time { return base })
	defer setRouterSessionMemoryNowForTesting(nil)

	RecordSessionDecision(SessionDecisionParams{
		SessionID:     "sess-agent",
		UserID:        "user-a",
		SelectedModel: "small",
		DecisionName:  "coding",
		TurnIndex:     0,
		Policy: map[string]interface{}{
			"decision_reason": "first_turn",
		},
		Timestamp: base,
	})
	RecordSessionUsage(SessionUsageParams{
		SessionID:                   "sess-agent",
		Model:                       "small",
		PromptTokens:                1000,
		CachedPromptTokens:          250,
		CacheWriteTokens:            125,
		EstimatedCachedPromptTokens: 500,
		CompletionTokens:            300,
		Cost:                        0.002,
		EstimatedCacheSavings:       0.0045,
		CacheAccountingSource:       "router_estimated",
		Timestamp:                   base.Add(2 * time.Second),
	})
	RecordSessionDecision(SessionDecisionParams{
		SessionID:     "sess-agent",
		PreviousModel: "small",
		SelectedModel: "frontier",
		DecisionName:  "math",
		TurnIndex:     1,
		Timestamp:     base.Add(10 * time.Second),
	})

	snapshot, ok := GetRouterSessionSnapshot("sess-agent", base.Add(20*time.Second))
	if !ok {
		t.Fatal("expected session memory snapshot")
	}
	if snapshot.CurrentModel != "frontier" {
		t.Fatalf("current model = %q, want frontier", snapshot.CurrentModel)
	}
	if snapshot.SwitchCount != 1 {
		t.Fatalf("switch count = %d, want 1", snapshot.SwitchCount)
	}
	if snapshot.CumulativeCachedTokens != 250 {
		t.Fatalf("cached tokens = %d, want 250", snapshot.CumulativeCachedTokens)
	}
	if snapshot.CumulativeCacheWriteTokens != 125 {
		t.Fatalf("cache-write tokens = %d, want 125", snapshot.CumulativeCacheWriteTokens)
	}
	if snapshot.CumulativeEstimatedCachedTokens != 500 {
		t.Fatalf("estimated cached tokens = %d, want 500", snapshot.CumulativeEstimatedCachedTokens)
	}
	if math.Abs(snapshot.CumulativeEstimatedCacheSavings-0.0045) > 1e-9 {
		t.Fatalf("estimated cache savings = %f, want 0.0045", snapshot.CumulativeEstimatedCacheSavings)
	}
	if snapshot.LastCacheAccountingSource != "router_estimated" {
		t.Fatalf("last cache accounting source = %q, want router_estimated", snapshot.LastCacheAccountingSource)
	}
	if snapshot.LastDecisionReason != "first_turn" {
		t.Fatalf("last decision reason = %q, want first_turn", snapshot.LastDecisionReason)
	}
	if snapshot.LastDecisionName != "math" {
		t.Fatalf("last decision name = %q, want math", snapshot.LastDecisionName)
	}
	if snapshot.IdleFor != 10*time.Second {
		t.Fatalf("idle = %s, want 10s", snapshot.IdleFor)
	}
}

func TestRouterSessionSnapshotSwitchState(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	base := time.Now().Truncate(time.Second)
	setRouterSessionMemoryNowForTesting(func() time.Time { return base.Add(6 * time.Minute) })
	defer setRouterSessionMemoryNowForTesting(nil)

	const sessionID = "switch-state"
	RecordSessionDecision(SessionDecisionParams{
		SessionID:     sessionID,
		SelectedModel: "model-a",
		Timestamp:     base,
	})
	RecordSessionDecision(SessionDecisionParams{
		SessionID:     sessionID,
		PreviousModel: "model-a",
		SelectedModel: "model-b",
		Timestamp:     base.Add(10 * time.Second),
	})
	// Regular activity after the switch must refresh LastSeen but not
	// LastSwitchAt: cooldown measures the switch, not the conversation.
	RecordSessionUsage(SessionUsageParams{
		SessionID:        sessionID,
		Model:            "model-b",
		CompletionTokens: 1,
		Timestamp:        base.Add(5 * time.Minute),
	})

	snapshot, ok := GetRouterSessionSnapshot(sessionID, base.Add(5*time.Minute+time.Second))
	if !ok {
		t.Fatal("snapshot missing")
	}
	if !snapshot.LastSwitchAt.Equal(base.Add(10 * time.Second)) {
		t.Fatalf("last switch = %v, want the t+10s switch, not the t+5m activity", snapshot.LastSwitchAt)
	}
	if !snapshot.LastSeen.Equal(base.Add(5 * time.Minute)) {
		t.Fatalf("last seen = %v, want t+5m", snapshot.LastSeen)
	}

	// A session that never switched reports a zero switch time.
	RecordSessionDecision(SessionDecisionParams{
		SessionID:     "no-switch",
		SelectedModel: "model-a",
		Timestamp:     base,
	})
	fresh, _ := GetRouterSessionSnapshot("no-switch", base.Add(time.Minute))
	if !fresh.LastSwitchAt.IsZero() {
		t.Fatalf("never-switched session has LastSwitchAt = %v", fresh.LastSwitchAt)
	}

	// Persistence round-trip must keep the switch time.
	store := newFakeSessionStateStore()
	SetRouterSessionStateStore(store)
	defer SetRouterSessionStateStore(nil)
	ResetRouterSessionMemoryForTesting()
	RecordSessionDecision(SessionDecisionParams{
		SessionID: sessionID, SelectedModel: "model-a", Timestamp: base,
	})
	RecordSessionDecision(SessionDecisionParams{
		SessionID: sessionID, PreviousModel: "model-a", SelectedModel: "model-b",
		Timestamp: base.Add(10 * time.Second),
	})
	ResetRouterSessionMemoryForTesting()
	recovered, ok := GetRouterSessionSnapshot(sessionID, base.Add(20*time.Second))
	if !ok {
		t.Fatal("snapshot did not recover from the shared store")
	}
	if !recovered.LastSwitchAt.Equal(base.Add(10 * time.Second)) {
		t.Fatalf("last switch lost across restart: %v", recovered.LastSwitchAt)
	}
}

func TestSwitchTimestampsWindowCount(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	base := time.Now().Truncate(time.Second)
	setRouterSessionMemoryNowForTesting(func() time.Time { return base.Add(30 * time.Minute) })
	defer setRouterSessionMemoryNowForTesting(nil)

	const sessionID = "switch-window"
	ConfigureTurnOutcomeWindow(sessionID, 8, 15*time.Minute, base)
	switchAt := func(previous, next string, at time.Time) {
		RecordSessionDecision(SessionDecisionParams{
			SessionID: sessionID, PreviousModel: previous, SelectedModel: next, Timestamp: at,
		})
	}
	switchAt("", "model-a", base)
	switchAt("model-a", "model-b", base.Add(time.Minute))
	switchAt("model-b", "model-a", base.Add(2*time.Minute))

	snapshot, ok := GetRouterSessionSnapshot(sessionID, base.Add(10*time.Minute))
	if !ok {
		t.Fatal("snapshot missing")
	}
	if snapshot.SwitchCount != 2 {
		t.Fatalf("lifetime switch count = %d, want 2", snapshot.SwitchCount)
	}
	if got := CountRecentSwitches(snapshot.SwitchTimestamps, 15*time.Minute, base.Add(10*time.Minute)); got != 2 {
		t.Fatalf("window count = %d, want 2 inside 15m", got)
	}
	if got := CountRecentSwitches(snapshot.SwitchTimestamps, 30*time.Second, base.Add(10*time.Minute)); got != 0 {
		t.Fatalf("window count = %d, want 0 inside 30s", got)
	}

	// A later switch prunes the series by the session's window TTL.
	switchAt("model-a", "model-b", base.Add(20*time.Minute))
	snapshot, _ = GetRouterSessionSnapshot(sessionID, base.Add(21*time.Minute))
	if len(snapshot.SwitchTimestamps) != 1 || snapshot.SwitchTimestamps[0] != base.Add(20*time.Minute).UnixMilli() {
		t.Fatalf("stale switch timestamps not pruned: %v", snapshot.SwitchTimestamps)
	}

	// Persistence round-trip keeps the series.
	store := newFakeSessionStateStore()
	SetRouterSessionStateStore(store)
	defer SetRouterSessionStateStore(nil)
	ResetRouterSessionMemoryForTesting()
	switchAt("", "model-a", base)
	switchAt("model-a", "model-b", base.Add(time.Minute))
	ResetRouterSessionMemoryForTesting()
	recovered, ok := GetRouterSessionSnapshot(sessionID, base.Add(2*time.Minute))
	if !ok || len(recovered.SwitchTimestamps) != 1 {
		t.Fatalf("switch timestamps lost across restart: ok=%v %+v", ok, recovered)
	}
}

func TestRouterSessionMemoryRecordsTieredCacheWriteUsage(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()

	RecordSessionUsage(SessionUsageParams{
		SessionID:          "tiered-writes",
		Model:              "anthropic/claude-3-7-sonnet",
		PromptTokens:       1000,
		CachedPromptTokens: 200,
		CacheWrite5mTokens: 300,
		CacheWrite1hTokens: 100,
		CompletionTokens:   50,
		Cost:               0.005,
		Timestamp:          now,
	})

	snapshot, ok := GetRouterSessionSnapshot("tiered-writes", now)
	if !ok {
		t.Fatal("expected session snapshot")
	}
	if snapshot.CumulativePromptTokens != 1000 {
		t.Fatalf("prompt tokens = %d, want 1000", snapshot.CumulativePromptTokens)
	}
	if snapshot.CumulativeCachedTokens != 200 {
		t.Fatalf("cached tokens = %d, want 200", snapshot.CumulativeCachedTokens)
	}
	// Derived from 5m (300) + 1h (100) = 400
	if snapshot.CumulativeCacheWriteTokens != 400 {
		t.Fatalf("cache write tokens = %d, want 400", snapshot.CumulativeCacheWriteTokens)
	}
}

func TestRouterSessionMemoryEvictionScanThrottled(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	base := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)

	s := globalRouterSessionMemory
	s.mu.Lock()
	s.evictExpiredLocked(base)
	s.sessions["stale"] = &routerSessionState{sessionID: "stale", lastSeen: base.Add(-2 * routerMemoryTTL)}
	s.evictExpiredLocked(base.Add(evictInterval / 2))
	_, present := s.sessions["stale"]
	s.mu.Unlock()
	if !present {
		t.Fatal("sweep must be skipped within evictInterval of the last sweep")
	}

	s.mu.Lock()
	s.evictExpiredLocked(base.Add(evictInterval + time.Second))
	_, present = s.sessions["stale"]
	s.mu.Unlock()
	if present {
		t.Fatal("sweep must run once evictInterval has elapsed")
	}
}

func TestRouterSessionMemoryExpiredSessionStartsFreshBeforeSweep(t *testing.T) {
	ResetForTesting()
	t.Cleanup(ResetForTesting)
	base := time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)

	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "model-a", Timestamp: base})
	RecordSessionUsage(SessionUsageParams{SessionID: "s", Model: "model-a", PromptTokens: 10, Timestamp: base})

	// The session returns after its TTL, inside the throttle window of a sweep
	// that ran just before the entry expired.
	returned := base.Add(routerMemoryTTL + time.Second)
	s := globalRouterSessionMemory
	s.mu.Lock()
	s.lastEvict = returned.Add(-time.Second)
	s.mu.Unlock()
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "model-b", Timestamp: returned})
	RecordSessionServedTurn("s", "model-b")

	snapshot, ok := GetRouterSessionSnapshot("s", returned)
	if !ok {
		t.Fatal("expected the returning session to be recorded")
	}
	if snapshot.SwitchCount != 0 || snapshot.TurnCount != 1 || snapshot.CumulativePromptTokens != 0 {
		t.Fatalf("expired session must start fresh: switches=%d turns=%d prompt=%d",
			snapshot.SwitchCount, snapshot.TurnCount, snapshot.CumulativePromptTokens)
	}
	if len(snapshot.ModelTurns) != 1 || snapshot.ModelTurns["model-b"] != 1 {
		t.Fatalf("expired session must not keep old model turns: %v", snapshot.ModelTurns)
	}
}

// The user turn a session was last decided at is read from this Router's own
// memory, for as long as it keeps the session.
func TestLocalDecisionTurnIsThisRoutersOwn(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	store := &fakeRouterSessionStateStore{}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	at := time.Now()
	RecordSessionDecision(SessionDecisionParams{SessionID: "session", SelectedModel: "model", DecisionTurn: 3, Timestamp: at})
	if turn, ok := LocalDecisionTurn("session", at.Add(routerMemoryTTL)); !ok || turn != 3 {
		t.Fatalf("turn = %d, %v, want 3", turn, ok)
	}
	if _, ok := LocalDecisionTurn("session", at.Add(routerMemoryTTL+time.Second)); ok {
		t.Fatal("a session past its time is still known")
	}
	ResetRouterSessionMemoryForTesting()
	if _, ok := LocalDecisionTurn("session", at); ok {
		t.Fatal("the shared store was asked")
	}
}
