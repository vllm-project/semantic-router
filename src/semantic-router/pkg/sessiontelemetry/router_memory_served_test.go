package sessiontelemetry

import (
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The fallback candidate that answered takes the session over from the model
// the request was routed to, unless a newer dispatch has taken it since.
func TestServedModelTakesOverTheRoutedModel(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "fail-model", Timestamp: now})
	RecordSessionServedModel("s", "fail-model", "cheap-model", &config.ModelRef{Model: "cheap-model"})
	snapshot, _ := GetRouterSessionSnapshot("s", now)
	if snapshot.CurrentModel != "cheap-model" || snapshot.CurrentCandidate == nil || snapshot.CurrentCandidate.Model != "cheap-model" {
		t.Fatalf("snapshot after the fallback = %+v", snapshot)
	}
	if model, _ := GetLastModel("s"); model != "cheap-model" {
		t.Fatalf("last model = %q", model)
	}

	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "main-model", TurnIndex: 1, Timestamp: now})
	RecordSessionServedModel("s", "cheap-model", "other-model", nil)
	if snapshot, _ = GetRouterSessionSnapshot("s", now); snapshot.CurrentModel != "main-model" {
		t.Fatalf("a late fallback replaced a newer dispatch: %q", snapshot.CurrentModel)
	}
}

// Handed over for a decision, the session changes hands only while that
// decision is its last: a newer decision keeps its model, even the same one.
func TestServedModelForADecisionLeavesANewerDecision(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "fail-model", DecisionTurn: 1, Timestamp: now})
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "fail-model", TurnIndex: 2, DecisionTurn: 3, Timestamp: now})
	if RecordSessionServedModelForDecision("s", 1, "fail-model", "cheap-model", nil) {
		t.Fatal("an answer to an older decision took the session over")
	}
	if snapshot, _ := GetRouterSessionSnapshot("s", now); snapshot.CurrentModel != "fail-model" {
		t.Fatalf("current model = %q", snapshot.CurrentModel)
	}
	if !RecordSessionServedModelForDecision("s", 3, "fail-model", "cheap-model", nil) {
		t.Fatal("an answer to the last decision did not take the session over")
	}
	if snapshot, _ := GetRouterSessionSnapshot("s", now); snapshot.CurrentModel != "cheap-model" {
		t.Fatalf("current model = %q", snapshot.CurrentModel)
	}
}

// A request held apart from the session, a subagent's or a side request's,
// counts in the session's usage without naming its model or its cache.
func TestApartUsageLeavesTheSessionModelAndReceipt(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	RecordSessionUsage(SessionUsageParams{SessionID: "s", Model: "side-model", PromptTokens: 100, CacheReported: true, Apart: true, Timestamp: now})
	snapshot, _ := GetRouterSessionSnapshot("s", now)
	if snapshot.CurrentModel != "" || snapshot.LastCacheReceipt != nil || snapshot.CumulativePromptTokens != 100 {
		t.Fatalf("snapshot after apart usage = %+v", snapshot)
	}
}

// A turn counts for the model that served it, not for one that a dispatch, a
// fallback or a handover only names. Who owns the session does not change.
func TestOnlyAServedTurnIsCounted(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	RecordSessionServedTurn("s", "main-model")
	if _, ok := GetRouterSessionSnapshot("s", now); ok {
		t.Fatal("a served turn made up a session")
	}
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "main-model", Timestamp: now})
	RecordSessionServedTurn("s", "main-model")
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "fail-model", TurnIndex: 1, Timestamp: now})
	RecordSessionServedModel("s", "fail-model", "other-model", nil)
	snapshot, _ := GetRouterSessionSnapshot("s", now)
	if len(snapshot.ModelTurns) != 1 || snapshot.ModelTurns["main-model"] != 1 || snapshot.CurrentModel != "other-model" {
		t.Fatalf("snapshot after the failures = %+v", snapshot)
	}
}

// A model's first served turn reaches the shared store at once, for a session's
// next turn on another Router.
func TestAModelsFirstServedTurnIsStored(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	store := &fakeRouterSessionStateStore{}
	SetRouterSessionStateStore(store)
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	RecordSessionDecision(SessionDecisionParams{SessionID: "s", SelectedModel: "main-model", Timestamp: time.Now()})
	before := store.saved
	RecordSessionServedTurn("s", "main-model")
	if store.saved != before+1 || store.snapshot.ModelTurns["main-model"] != 1 {
		t.Fatalf("saved %d times, snapshot = %+v", store.saved-before, store.snapshot)
	}
	RecordSessionServedTurn("s", "main-model")
	if store.saved != before+1 {
		t.Fatalf("a later turn was stored by itself: %d", store.saved-before)
	}
}
